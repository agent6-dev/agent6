// SPDX-License-Identifier: Apache-2.0
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;

use crate::ChildSpec;

#[test]
fn environment_keeps_byte_pairs_and_duplicates_before_missing_defaults() {
    let path = OsStr::new("PATH");
    let home = OsStr::new("HOME");
    let raw = (OsStr::from_bytes(b"PATH\xff"), OsStr::from_bytes(b"\xfe"));
    let mut spec = ChildSpec {
        argv: vec![OsStr::new("true")],
        env: vec![raw],
        memory_limit_mib: 0,
        timeout_s: 0.0,
        checkin_s: 0.0,
    };
    assert_eq!(
        spec.environment().collect::<Vec<_>>(),
        [
            raw,
            (path, OsStr::new("/usr/bin:/bin")),
            (home, OsStr::new("/home"))
        ]
    );

    spec.env.extend([
        (home, OsStr::new("")),
        (path, raw.1),
        (path, OsStr::new("/last")),
    ]);
    assert_eq!(spec.environment().collect::<Vec<_>>(), spec.env);
}
