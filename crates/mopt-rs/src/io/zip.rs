//! ZIP archives of a few files kept in memory: each entry a raw DEFLATE stream (or stored where
//! that is not shorter) with its CRC-32, names in UTF-8, as the .ZIP application note of PKWARE
//! describes them (APPNOTE 6.3.3, without ZIP64: at most 65535 entries and 4 GiB).
//!
//! The entries carry no clock time (1980-01-01, the first the format has): the same files give
//! the same archive.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeSet;

use crate::core_infra::viz::checksum::crc32;
use crate::core_infra::viz::deflate::deflate_fixed;
use crate::error::{MoptError, MoptResult};

/// 1980-01-01 in the date of MS-DOS.
const FIRST_DAY: u16 = 0x0021;

/// The names are UTF-8.
const UTF8_NAMES: u16 = 1 << 11;

/// An archive being written.
#[derive(Debug, Default)]
pub struct ZipWriter {
    out: Vec<u8>,
    central: Vec<u8>,
    names: BTreeSet<String>,
}

fn size32(n: usize) -> MoptResult<u32> {
    u32::try_from(n)
        .map_err(|_| MoptError::unsupported("a ZIP archive beyond 4 GiB (ZIP64 is not written)"))
}

fn put16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

impl ZipWriter {
    /// An empty archive.
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Whether it has no entry.
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Add the file `name` (directories by `/`, relative, without `..`, not twice) with `data`.
    pub fn add(&mut self, name: &str, data: &[u8]) -> MoptResult<()> {
        let relative = !name.is_empty()
            && !name.contains(['\\', ':'])
            && name
                .split('/')
                .all(|p| !p.is_empty() && p != "." && p != "..");
        if !relative {
            return Err(MoptError::config(format!(
                "'{name}' is not a relative path for a ZIP archive"
            )));
        }
        let length = u16::try_from(name.len())
            .map_err(|_| MoptError::config("a name too long for a ZIP archive"))?;
        if self.names.len() >= usize::from(u16::MAX) {
            return Err(MoptError::unsupported(
                "a ZIP archive of more than 65535 files (ZIP64 is not written)",
            ));
        }
        if !self.names.insert(name.to_string()) {
            return Err(MoptError::config(format!(
                "'{name}' is twice in the ZIP archive"
            )));
        }
        let packed = deflate_fixed(data);
        let (method, body) = if packed.len() < data.len() {
            (8u16, packed.as_slice())
        } else {
            (0u16, data)
        };
        let offset = size32(self.out.len())?;
        let mut common = Vec::with_capacity(26);
        put16(&mut common, 20); // the version needed: 2.0
        put16(&mut common, UTF8_NAMES);
        put16(&mut common, method);
        put16(&mut common, 0); // 00:00
        put16(&mut common, FIRST_DAY);
        put32(&mut common, crc32(data));
        put32(&mut common, size32(body.len())?);
        put32(&mut common, size32(data.len())?);
        put16(&mut common, length);
        put16(&mut common, 0); // no extra field
        put32(&mut self.out, 0x0403_4B50);
        self.out.extend_from_slice(&common);
        self.out.extend_from_slice(name.as_bytes());
        self.out.extend_from_slice(body);
        put32(&mut self.central, 0x0201_4B50);
        put16(&mut self.central, 20); // made by: 2.0, MS-DOS attributes
        self.central.extend_from_slice(&common);
        put16(&mut self.central, 0); // no comment
        put16(&mut self.central, 0); // the first disk
        put16(&mut self.central, 0);
        put32(&mut self.central, 0);
        put32(&mut self.central, offset);
        self.central.extend_from_slice(name.as_bytes());
        Ok(())
    }

    /// The bytes of the archive.
    pub fn finish(mut self) -> MoptResult<Vec<u8>> {
        let start = size32(self.out.len())?;
        let size = size32(self.central.len())?;
        size32(self.out.len() + self.central.len())?;
        let count = self.names.len() as u16;
        self.out.append(&mut self.central);
        put32(&mut self.out, 0x0605_4B50);
        put16(&mut self.out, 0);
        put16(&mut self.out, 0);
        put16(&mut self.out, count);
        put16(&mut self.out, count);
        put32(&mut self.out, size);
        put32(&mut self.out, start);
        put16(&mut self.out, 0);
        Ok(self.out)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    fn at16(b: &[u8], i: usize) -> usize {
        usize::from(u16::from_le_bytes([b[i], b[i + 1]]))
    }

    fn at32(b: &[u8], i: usize) -> usize {
        u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize
    }

    #[test]
    fn an_archive_lists_its_files_where_they_are() {
        let mut z = ZipWriter::new();
        let long = "C 0.0 0.0 0.0\n".repeat(200);
        z.add("EQ/EQ0.xyz", long.as_bytes()).unwrap();
        z.add("README.txt", b"a").unwrap();
        assert_eq!(z.len(), 2);
        let bytes = z.finish().unwrap();
        let end = bytes.len() - 22;
        assert_eq!(at32(&bytes, end), 0x0605_4B50);
        assert_eq!((at16(&bytes, end + 8), at16(&bytes, end + 10)), (2, 2));
        let (size, start) = (at32(&bytes, end + 12), at32(&bytes, end + 16));
        assert_eq!(start + size, end);
        let mut p = start;
        for (name, data, method) in [("EQ/EQ0.xyz", long.as_bytes(), 8), ("README.txt", b"a", 0)] {
            assert_eq!(at32(&bytes, p), 0x0201_4B50);
            assert_eq!(at16(&bytes, p + 10), method, "{name}");
            assert_eq!(at32(&bytes, p + 16), crc32(data) as usize);
            assert_eq!(at32(&bytes, p + 24), data.len());
            let n = at16(&bytes, p + 28);
            assert_eq!(&bytes[p + 46..p + 46 + n], name.as_bytes());
            // The local header says the same of the file.
            let o = at32(&bytes, p + 42);
            assert_eq!(at32(&bytes, o), 0x0403_4B50);
            assert_eq!(&bytes[o + 4..o + 30], &bytes[p + 6..p + 32]);
            assert_eq!(&bytes[o + 30..o + 30 + n], name.as_bytes());
            if method == 0 {
                assert_eq!(&bytes[o + 30 + n..o + 30 + n + data.len()], data);
            }
            p += 46 + n;
        }
        assert_eq!(p, end);
    }

    #[test]
    fn names_that_leave_the_directory_or_repeat_are_refused() {
        let mut z = ZipWriter::new();
        for bad in ["", "/a", "../a", "a/../b", "C:/a", "a\\b", "a//b"] {
            assert!(z.add(bad, b"x").is_err(), "{bad}");
        }
        z.add("a", b"x").unwrap();
        assert!(z.add("a", b"x").is_err());
    }
}
