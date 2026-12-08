//! The one opener: how gix opens a repository, with the operator's settings the request carries.

use std::path::{Path, PathBuf};

use gix::bstr::BString;

use crate::error::{Error, Kind, OrFail, Result};

/// The largest object or repository file read in full, in bytes; larger blobs diff as binary.
pub const OBJECT_LIMIT: u64 = 64 << 20;

/// The whole of a file of the repository, an error past `OBJECT_LIMIT` bytes: the repository
/// sets its size.
pub fn read_file(path: &Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut data = Vec::new();
    std::fs::File::open(path)?
        .take(OBJECT_LIMIT + 1)
        .read_to_end(&mut data)?;
    if data.len() as u64 > OBJECT_LIMIT {
        let message = format!("{} is larger than {OBJECT_LIMIT} bytes", path.display());
        return Err(std::io::Error::new(
            std::io::ErrorKind::FileTooLarge,
            message,
        ));
    }
    Ok(data)
}

/// The operator's own settings, from the request: every repository opened here gets them.
#[derive(Debug, Clone, Default)]
pub struct OpenOptions {
    /// `user.name` and `user.email`, each where the operator's config sets it.
    pub identity: Vec<(&'static str, BString)>,
    /// The content of the operator's global excludes file.
    pub excludes: Option<BString>,
}

/// The context every operation on the request's repository gets.
pub struct Ctx {
    pub repo: gix::Repository,
    /// The checkout's root directory.
    pub checkout: PathBuf,
    pub options: OpenOptions,
}

/// Whether a directory holds a git dir's own files: HEAD, objects and refs.
fn laid_out_as_git_dir(dir: &Path) -> bool {
    dir.join("HEAD").is_file() && dir.join("objects").is_dir() && dir.join("refs").is_dir()
}

/// The checkout holding `path`: the nearest directory with a `.git` entry. A path inside a
/// `.git` directory, or below a directory laid out as a git dir, is in no checkout, as
/// `safe.bareRepository=explicit` has it for git.
pub fn checkout_of(path: &Path) -> Option<PathBuf> {
    let start = std::path::absolute(path).ok()?;
    for dir in start.ancestors() {
        if dir.file_name().is_some_and(|n| n == ".git") || laid_out_as_git_dir(dir) {
            return None;
        }
        if dir.join(".git").symlink_metadata().is_ok() {
            return Some(dir.to_path_buf());
        }
    }
    None
}

fn gix_options(options: &OpenOptions) -> gix::open::Options {
    let mut overrides: Vec<BString> = vec![
        // The stored commit: a replace ref or a commit-graph's copy can name another tree.
        "core.useReplaceRefs=false".into(),
        "core.commitGraph=false".into(),
        format!("gitoxide.objects.allocLimit={OBJECT_LIMIT}").into(),
        format!("core.bigFileThreshold={OBJECT_LIMIT}").into(),
    ];
    for (key, value) in &options.identity {
        let mut pair = BString::from(format!("{key}="));
        pair.extend_from_slice(value);
        overrides.push(pair);
    }
    gix::open::Options::isolated()
        .with_enforced_trust(gix::sec::Trust::Reduced)
        .config_overrides(overrides)
}

/// Open the repository at `path` as every repository here is opened: isolated from the
/// environment and the operator's files, at reduced trust, with every full object read hashed.
pub fn open_here(path: &Path, options: &OpenOptions) -> Result<gix::Repository> {
    let mut repo = gix::open_opts(path, gix_options(options)).map_err(crate::error::from_any)?;
    repo.objects.verify_hashes = true;
    Ok(repo)
}

/// Open the repository whose checkout holds `path`; refused when gix cannot open it (a `.git`
/// that names no repository, a config it cannot read), as git's refusal reads on master.
pub fn open(path: &Path, options: &OpenOptions) -> Result<Ctx> {
    if !path.is_dir() {
        return Err(Error::refused(format!(
            "agent6 runs no git in {}: the directory does not exist",
            path.display()
        )));
    }
    let checkout = checkout_of(path).ok_or_else(|| {
        Error::new(
            Kind::NotARepository,
            format!("Not a git repository: {}", path.display()),
        )
    })?;
    let mut repo = open_here(&checkout, options).map_err(|e| {
        Error::refused(format!(
            "agent6 runs no git in {}: gix could not open its repository ({})",
            checkout.display(),
            e.message
        ))
    })?;
    repo.object_cache_size_if_unset(4 << 20);
    Ok(Ctx {
        repo,
        checkout,
        options: options.clone(),
    })
}

/// The ignore rules of `repo` as git applies them to its working tree: `.gitignore` files,
/// `info/exclude`, then the operator's global excludes from the request, read from memory.
pub fn excludes<'r>(
    repo: &'r gix::Repository,
    options: &OpenOptions,
    index: &gix::index::State,
) -> Result<gix::AttributeStack<'r>> {
    let parse = repo.ignore_pattern_parser().or_fail()?;
    let mut globals = gix::ignore::Search::default();
    if let Some(text) = &options.excludes {
        globals
            .add_patterns_buffer(text, "core.excludesFile", None, parse)
            .or_fail()?;
    }
    let mut buf = Vec::with_capacity(512);
    // gix's own order: the excludes file first, so `info/exclude` overrides it, as in git.
    let info =
        gix::ignore::Search::from_git_dir(repo.common_dir(), None, &mut buf, parse).or_fail()?;
    globals.patterns.extend(info.patterns);
    let case = if repo.filesystem_options().or_fail()?.ignore_case {
        gix::glob::pattern::Case::Fold
    } else {
        gix::glob::pattern::Case::Sensitive
    };
    let source = gix::worktree::stack::state::ignore::Source::WorktreeThenIdMappingIfNotSkipped;
    let ignore =
        gix::worktree::stack::state::Ignore::new(Default::default(), globals, None, source, parse);
    let state = gix::worktree::stack::State::IgnoreStack(ignore);
    let mappings = state.id_mappings_from_index(index, index.path_backing(), case);
    let root = repo.workdir().unwrap_or(repo.git_dir());
    Ok(gix::AttributeStack::new(
        gix::worktree::Stack::new(root, state, case, buf, mappings),
        repo,
    ))
}

/// gix's directory walk of the whole working tree, [`excludes`] deciding what is ignored.
pub fn dirwalk(
    repo: &gix::Repository,
    options: &OpenOptions,
    index: &gix::index::State,
    patterns: &[BString],
    walk: gix::dirwalk::Options,
    delegate: &mut dyn gix::dir::walk::Delegate,
) -> Result<()> {
    let workdir = repo
        .workdir()
        .ok_or_else(|| Error::failed("a working tree is required for a directory walk"))?;
    let mut excludes = excludes(repo, options, index)?;
    let attributes_source = gix::worktree::stack::state::attributes::Source::WorktreeThenIdMapping;
    let (mut search, mut attributes) = repo
        .pathspec(false, patterns, true, index, attributes_source)
        .or_fail()?
        .into_parts();
    let git_dir_realpath = gix::path::realpath_opts(
        repo.git_dir(),
        repo.current_dir(),
        gix::path::realpath::MAX_SYMLINKS,
    )
    .or_fail()?;
    let ignore_case = repo.filesystem_options().or_fail()?.ignore_case;
    let accelerate_lookup = ignore_case.then(|| index.prepare_icase_backing());
    let mut pathspec_attributes =
        |rela: &gix::bstr::BStr, case, is_dir: bool, out: &mut gix::attrs::search::Outcome| {
            let mode = if is_dir {
                gix::index::entry::Mode::DIR
            } else {
                gix::index::entry::Mode::FILE
            };
            attributes.as_mut().is_some_and(|stack| {
                stack
                    .set_case(case)
                    .at_entry(rela, Some(mode), &repo.objects)
                    .is_ok_and(|platform| platform.matching_attributes(out))
            })
        };
    gix::dir::walk(
        workdir,
        gix::dir::walk::Context {
            should_interrupt: None,
            git_dir_realpath: git_dir_realpath.as_ref(),
            current_dir: repo.current_dir(),
            index,
            ignore_case_index_lookup: accelerate_lookup.as_ref(),
            pathspec: &mut search,
            pathspec_attributes: &mut pathspec_attributes,
            excludes: Some(&mut *excludes),
            objects: &repo.objects,
            explicit_traversal_root: Some(workdir),
        },
        walk.into(),
        delegate,
    )
    .or_fail()?;
    Ok(())
}
