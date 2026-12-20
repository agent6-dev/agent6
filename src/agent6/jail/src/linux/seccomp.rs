// SPDX-License-Identifier: Apache-2.0
//! The syscall filter for both confined levels.

use std::io;

use seccompiler::{BpfProgram, SeccompAction, SeccompFilter, TargetArch};

use super::plan;

pub fn apply_seccomp() -> io::Result<()> {
    // PR_SET_NO_NEW_PRIVS
    let rc = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let arch = if cfg!(target_arch = "x86_64") {
        TargetArch::x86_64
    } else if cfg!(target_arch = "aarch64") {
        TargetArch::aarch64
    } else {
        // Fail closed: `full` and `partial` promise a seccomp filter, and a
        // silent no-op would report isolation that was never installed. The
        // supported set is mirrored by sandbox/detect.py (auto degrades,
        // explicit refuses, both before this point on agent6's own path).
        return Err(io::Error::other(
            "no seccomp filter for this architecture (filters exist for \
             x86_64 and aarch64); set isolation = \"none\" to run without one",
        ));
    };

    let mut rules: std::collections::BTreeMap<i64, Vec<seccompiler::SeccompRule>> =
        plan::DENIED_SYSCALLS.iter().map(|s| (*s, vec![])).collect();

    // One rule per bit: rules for a syscall are OR-ed, conditions within a rule
    // are AND-ed, so a single MaskedEq(0o6000) would only catch a mode that set
    // BOTH -- `chmod 4755` sets just S_ISUID.
    for (syscall, mode_arg, flags) in plan::setid_writes() {
        for bit in plan::SETID_BITS {
            let mut conds = vec![seccompiler::SeccompCondition::new(
                mode_arg,
                seccompiler::SeccompCmpArgLen::Dword,
                seccompiler::SeccompCmpOp::MaskedEq(bit),
                bit,
            )
            .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))?];
            if let Some((flags_arg, wanted)) = flags {
                conds.push(
                    seccompiler::SeccompCondition::new(
                        flags_arg,
                        seccompiler::SeccompCmpArgLen::Dword,
                        seccompiler::SeccompCmpOp::MaskedEq(wanted as u64),
                        wanted as u64,
                    )
                    .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))?,
                );
            }
            rules.entry(syscall).or_default().push(
                seccompiler::SeccompRule::new(conds)
                    .map_err(|e| io::Error::other(format!("seccomp rule: {e}")))?,
            );
        }
    }

    // One rule per type: rules are OR-ed, conditions
    // AND-ed, so testing both types in one rule would match neither.
    for (syscall, mode_arg) in plan::MKNOD_SYSCALLS {
        let mut per_type = Vec::new();
        for kind in plan::DEVICE_TYPES {
            per_type.push(
                seccompiler::SeccompRule::new(vec![seccompiler::SeccompCondition::new(
                    mode_arg,
                    seccompiler::SeccompCmpArgLen::Dword,
                    seccompiler::SeccompCmpOp::MaskedEq(plan::FILE_TYPE_MASK),
                    kind,
                )
                .map_err(|e| io::Error::other(format!("seccomp cond: {e}")))?])
                .map_err(|e| io::Error::other(format!("seccomp rule: {e}")))?,
            );
        }
        rules.entry(syscall).or_default().append(&mut per_type);
    }

    let filter = SeccompFilter::new(
        rules,
        SeccompAction::Allow,                     // default
        SeccompAction::Errno(libc::EPERM as u32), // matched (denied)
        arch,
    )
    .map_err(|e| io::Error::other(format!("seccomp build: {e}")))?;
    let program: BpfProgram = filter
        .try_into()
        .map_err(|e| io::Error::other(format!("seccomp compile: {e}")))?;
    seccompiler::apply_filter(&program)
        .map_err(|e| io::Error::other(format!("seccomp apply: {e}")))?;
    Ok(())
}
