//! Calendar time for run-directory names (UTC; the standard library has no time-zone data).
//!
//! MultiOptPy: no counterpart (new in mopt-rs) (MultiOptPy uses `datetime` for run directory names
//!  in `optimization.py:Optimize._setup_directory`).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::time::{SystemTime, UNIX_EPOCH};

/// Broken-down UTC time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DateTime {
    /// Year.
    pub year: i64,
    /// Month (1-12).
    pub month: u32,
    /// Day (1-31).
    pub day: u32,
    /// Hour (0-23).
    pub hour: u32,
    /// Minute.
    pub minute: u32,
    /// Second.
    pub second: u32,
    /// Microsecond.
    pub micro: u32,
}

/// Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

impl DateTime {
    /// Time from microseconds since the Unix epoch.
    pub fn from_unix_micros(us: i64) -> Self {
        let secs = us.div_euclid(1_000_000);
        let micro = us.rem_euclid(1_000_000) as u32;
        let days = secs.div_euclid(86_400);
        let sod = secs.rem_euclid(86_400);
        let (year, month, day) = civil_from_days(days);
        Self {
            year,
            month,
            day,
            hour: (sod / 3600) as u32,
            minute: ((sod % 3600) / 60) as u32,
            second: (sod % 60) as u32,
            micro,
        }
    }

    /// Current UTC time.
    pub fn now_utc() -> Self {
        let us = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_micros()).unwrap_or(i64::MAX));
        Self::from_unix_micros(us)
    }

    /// `YYYY-MM-DD HH:MM:SS GMT (UTC+00:00)`.
    pub fn gmt(&self) -> String {
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02} GMT (UTC+00:00)",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )
    }

    /// `YYYY_MM_DD` (MultiOptPy's date directory).
    pub fn date_dir(&self) -> String {
        format!("{:04}_{:02}_{:02}", self.year, self.month, self.day)
    }

    /// `YYYY_MM_DD_HH_MM_SS_ffff` (MultiOptPy's timestamp: microseconds cut to four digits).
    pub fn timestamp(&self) -> String {
        format!(
            "{}_{:02}_{:02}_{:02}_{:04}",
            self.date_dir(),
            self.hour,
            self.minute,
            self.second,
            self.micro / 100
        )
    }
}

/// A wall-clock time in seconds, and in days, hours, minutes and seconds from a minute on:
/// `12.34 s`, `3725.00 s (1 h 02 min 05 s)`.
pub fn duration_text(d: std::time::Duration) -> String {
    let seconds = d.as_secs_f64();
    let whole = d.as_secs();
    if whole < 60 {
        return format!("{seconds:.2} s");
    }
    let (days, hours) = (whole / 86_400, whole % 86_400 / 3600);
    let mut parts = String::new();
    if days > 0 {
        parts.push_str(&format!("{days} d "));
    }
    if whole >= 3600 {
        parts.push_str(&format!("{hours} h "));
    }
    format!(
        "{seconds:.2} s ({parts}{:02} min {:02} s)",
        whole % 3600 / 60,
        whole % 60
    )
}

/// The two last lines of a log: how long it took since `start`, and when it ended.
pub fn end_lines(start: std::time::Instant) -> String {
    format!(
        "Total wall-clock time: {}\nEnded at: {}",
        duration_text(start.elapsed()),
        DateTime::now_utc().gmt()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_end_of_a_log_says_how_long_and_when() {
        use std::time::Duration;
        assert_eq!(duration_text(Duration::from_millis(12_340)), "12.34 s");
        assert_eq!(
            duration_text(Duration::from_secs(125)),
            "125.00 s (02 min 05 s)"
        );
        assert_eq!(
            duration_text(Duration::from_secs(90_061)),
            "90061.00 s (1 d 1 h 01 min 01 s)"
        );
        let t = DateTime::from_unix_micros(1_794_227_696_789_012);
        assert_eq!(t.gmt(), "2026-11-09 12:34:56 GMT (UTC+00:00)");
        let text = end_lines(std::time::Instant::now());
        assert_eq!(text.lines().count(), 2);
    }

    #[test]
    fn known_dates() {
        let t = DateTime::from_unix_micros(0);
        assert_eq!(t.timestamp(), "1970_01_01_00_00_00_0000");
        // 2026-11-09 12:34:56.789012 UTC.
        let t = DateTime::from_unix_micros(1_794_227_696_789_012);
        assert_eq!(t.timestamp(), "2026_11_09_12_34_56_7890");
        // Leap day.
        let t = DateTime::from_unix_micros(951_782_400_000_000);
        assert_eq!(t.date_dir(), "2000_02_29");
    }
}
