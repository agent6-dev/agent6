// SPDX-License-Identifier: Apache-2.0
//! Path decisions for the Linux root plan, given the launcher's observations.

use std::path::{Path, PathBuf};

use crate::Policy;

pub fn grant_source<'a>(policy: &'a Policy, grant: &'a Path) -> &'a Path {
    policy
        .grant_sources
        .iter()
        .find(|(name, _)| name == grant)
        .map_or(grant, |(_, real)| real)
}

/// Each batch excludes names in earlier batches, not duplicates within it.
pub fn extend_hidden(policy: &mut Policy, mut resolved: Vec<PathBuf>) {
    resolved.retain(|real| !policy.hide_paths.contains(real));
    policy.hide_paths.extend(resolved);

    // A grant exposes its source tree under the grant's name too.
    let mut aliases = Vec::new();
    for path in &policy.hide_paths {
        for (name, source) in &policy.grant_sources {
            let Ok(rel) = path.strip_prefix(source) else {
                continue;
            };
            let alias = if rel.as_os_str().is_empty() {
                name.clone()
            } else {
                name.join(rel)
            };
            if !policy.hide_paths.contains(&alias) {
                aliases.push(alias);
            }
        }
    }
    policy.hide_paths.extend(aliases);
}
