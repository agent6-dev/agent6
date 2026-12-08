//! Every type that crosses the process boundary: the request on stdin, the reply on stdout.
//!
//! Bytes as git stores them (paths, ref names, file content, patches, messages) travel as one
//! [`Bytes`] type, a base64 JSON string. Text travels as plain JSON: hex object ids, operation
//! names, error messages, numbers and status letters.

use base64::Engine;
use gix::bstr::{BStr, BString, ByteSlice};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

/// The request and reply shapes this program speaks; a request naming another is refused.
pub const PROTOCOL: u64 = 1;

/// Bytes as git stores them, base64 (standard alphabet, padded) in JSON.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Bytes(pub Vec<u8>);

impl Bytes {
    pub fn as_bstr(&self) -> &BStr {
        self.0.as_bstr()
    }

    pub fn into_path(self) -> std::path::PathBuf {
        use std::os::unix::ffi::OsStringExt;
        std::ffi::OsString::from_vec(self.0).into()
    }

    pub fn from_path(path: &std::path::Path) -> Self {
        Bytes(path.as_os_str().as_encoded_bytes().to_vec())
    }
}

impl From<BString> for Bytes {
    fn from(b: BString) -> Self {
        Bytes(b.into())
    }
}

impl From<Vec<u8>> for Bytes {
    fn from(b: Vec<u8>) -> Self {
        Bytes(b)
    }
}

impl Serialize for Bytes {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&base64::engine::general_purpose::STANDARD.encode(&self.0))
    }
}

impl<'de> Deserialize<'de> for Bytes {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = String::deserialize(d)?;
        base64::engine::general_purpose::STANDARD
            .decode(text.as_bytes())
            .map(Bytes)
            .map_err(|e| serde::de::Error::custom(format!("not base64: {e}")))
    }
}

/// A nullable field that must be present: `null` is a value, a missing field is an error.
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    Option::<T>::deserialize(d)
}

fn yes() -> bool {
    true
}

fn three() -> u32 {
    3
}

fn one() -> u32 {
    1
}

fn last_line() -> u32 {
    u32::MAX
}

fn whole_tree() -> Vec<Bytes> {
    vec![Bytes(b":/".to_vec())]
}

/// The operator's `user.name` and `user.email`, each null where their config sets none.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    #[serde(deserialize_with = "present")]
    pub name: Option<Bytes>,
    #[serde(deserialize_with = "present")]
    pub email: Option<Bytes>,
}

/// The one document on stdin.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    #[allow(dead_code, reason = "parse checks it before the other fields")]
    pub protocol: u64,
    /// A directory in the checkout every repository operation reads; null when the request
    /// holds only operations that need none.
    #[serde(deserialize_with = "present")]
    pub repository: Option<Bytes>,
    pub identity: Identity,
    /// The content of the operator's global excludes file; null when they have none.
    #[serde(deserialize_with = "present")]
    pub excludes: Option<Bytes>,
    /// Hex hashes of commit-graph contents an earlier process checked.
    pub checked_graphs: Vec<String>,
    pub operations: Vec<Value>,
}

/// A commit's author or committer.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Person {
    pub name: Bytes,
    pub email: Bytes,
    /// Seconds since the epoch.
    pub time: i64,
    /// Offset from UTC in seconds.
    pub offset: i32,
}

/// One edit of `update_refs`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefEdit {
    pub name: Bytes,
    /// The revision the ref moves to; null deletes it.
    #[serde(deserialize_with = "present")]
    pub new: Option<Bytes>,
    /// The id the ref must hold: null takes any value, "" or all zeros requires it absent.
    #[serde(deserialize_with = "present")]
    pub expected: Option<String>,
}

/// One operation: `op` names it, the other fields are its arguments.
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    InitRepo {
        path: Bytes,
        default_branch: Bytes,
    },
    CloneRepo {
        origin: Bytes,
        dest: Bytes,
        default_branch: Bytes,
    },
    ValidBranchName {
        name: Bytes,
    },
    ValidRefName {
        name: Bytes,
    },
    Toplevel,
    CommonDir,
    EmptyTree,
    Head,
    ResolveCommit {
        spec: Bytes,
    },
    Resolve {
        spec: Bytes,
    },
    ObjectExists {
        sha: String,
    },
    BlobAt {
        rev: Bytes,
        path: Bytes,
        #[serde(default)]
        max_bytes: Option<u64>,
    },
    ReadBlob {
        sha: String,
        max_bytes: u64,
    },
    Refs {
        /// Only the refs whose name starts with it; null lists every ref, and an empty prefix
        /// is a bad request.
        #[serde(default)]
        prefix: Option<Bytes>,
    },
    CommitTips {
        #[serde(default = "yes")]
        head: bool,
    },
    MergeBases {
        one: Bytes,
        two: Bytes,
    },
    Log {
        tips: Vec<Bytes>,
        #[serde(default)]
        hidden: Vec<Bytes>,
        #[serde(default)]
        limit: Option<usize>,
        #[serde(default)]
        grep: Option<Bytes>,
        #[serde(default)]
        topo: bool,
    },
    IsShallow,
    CommitInfo {
        rev: Bytes,
    },
    TreeFiles {
        rev: Bytes,
    },
    TreeEntries {
        rev: Bytes,
    },
    TreeEntry {
        rev: Bytes,
        path: Bytes,
    },
    TrackedFiles,
    IndexEntries,
    ConfigValues {
        key: Bytes,
    },
    Unignored {
        paths: Vec<Bytes>,
    },
    Blame {
        rev: Bytes,
        path: Bytes,
        #[serde(default = "one")]
        start: u32,
        #[serde(default = "last_line")]
        end: u32,
        #[serde(default)]
        ignore_revs: Vec<Bytes>,
        #[serde(default)]
        contents: Option<Bytes>,
    },
    Search {
        /// null searches the working tree.
        #[serde(deserialize_with = "present")]
        rev: Option<Bytes>,
        pattern: Bytes,
    },
    StashPush {
        message: Bytes,
        #[serde(default)]
        exclude: Vec<Bytes>,
    },
    StashList,
    StashApply {
        sha: String,
    },
    StashDrop {
        sha: String,
    },
    Status {
        #[serde(default)]
        ignored: bool,
    },
    ChangedFiles {
        base: Bytes,
        head: Bytes,
    },
    NameStatus {
        base: Bytes,
        head: Bytes,
        #[serde(default = "yes")]
        renames: bool,
    },
    Patch {
        base: Bytes,
        head: Bytes,
        #[serde(default)]
        paths: Option<Vec<Bytes>>,
        #[serde(default = "three")]
        context: u32,
    },
    CommitDiff {
        rev: Bytes,
    },
    WorktreeChanges {
        rev: Bytes,
        #[serde(default)]
        exclude: Vec<Bytes>,
        #[serde(default = "yes")]
        untracked: bool,
    },
    WorktreePatch {
        rev: Bytes,
        #[serde(default)]
        exclude: Vec<Bytes>,
        #[serde(default = "yes")]
        untracked: bool,
        #[serde(default)]
        paths: Option<Vec<Bytes>>,
        #[serde(default = "three")]
        context: u32,
    },
    WorktreeTree {
        #[serde(default)]
        seed: Option<Bytes>,
        #[serde(default)]
        exclude: Vec<Bytes>,
    },
    ChainCommit {
        ref_name: Bytes,
        message: Bytes,
        #[serde(default)]
        fallback: Option<Bytes>,
        #[serde(default)]
        exclude: Vec<Bytes>,
    },
    CommitTree {
        tree_rev: Bytes,
        parents: Vec<Bytes>,
        message: Bytes,
        #[serde(default)]
        author: Option<Person>,
        #[serde(default)]
        committer: Option<Person>,
    },
    UpdateRef {
        ref_name: Bytes,
        new: Bytes,
        #[serde(default)]
        expected: Option<Bytes>,
        #[serde(default)]
        message: Bytes,
    },
    UpdateRefs {
        edits: Vec<RefEdit>,
        #[serde(default)]
        message: Bytes,
    },
    DeleteRef {
        ref_name: Bytes,
    },
    MergeTree {
        ours: Bytes,
        theirs: Bytes,
        #[serde(default)]
        base: Option<Bytes>,
    },
    /// `expected`: the hex id `ref_name` must hold, "" when it must not exist.
    Commit {
        ref_name: Bytes,
        message: Bytes,
        tree_rev: Bytes,
        parents: Vec<Bytes>,
        expected: String,
    },
    CheckoutDetached {
        rev: Bytes,
    },
    SwitchBranch {
        name: Bytes,
    },
    CreateBranch {
        name: Bytes,
        #[serde(default)]
        start_point: Option<Bytes>,
    },
    SyncWorktree {
        from_rev: Bytes,
        to_rev: Bytes,
    },
    RestoreChildTrees {
        end: Bytes,
        #[serde(default)]
        index_rev: Option<Bytes>,
    },
    RestoreWorktreeFile {
        rel: Bytes,
    },
    StagePaths {
        paths: Vec<Bytes>,
    },
    AddToIndex {
        #[serde(default = "whole_tree")]
        specs: Vec<Bytes>,
        #[serde(default)]
        exclude: Vec<Bytes>,
        #[serde(default)]
        flags: Vec<String>,
    },
    UnstagePaths {
        paths: Vec<Bytes>,
    },
    CommitIndex {
        message: Bytes,
        #[serde(default)]
        author: Option<Person>,
        #[serde(default)]
        committer: Option<Person>,
    },
    CommitPaths {
        message: Bytes,
        paths: Vec<Bytes>,
        #[serde(default)]
        author: Option<Person>,
        #[serde(default)]
        committer: Option<Person>,
    },
    TreeWithWorktreePaths {
        tree: Bytes,
        paths: Vec<Bytes>,
    },
    BringForward {
        old: Bytes,
        new: Bytes,
    },
    DiffStat {
        base: Bytes,
        head: Bytes,
        #[serde(default)]
        paths: Option<Vec<Bytes>>,
    },
    SubmoduleStatus {
        rel: Bytes,
    },
    TreeWithPathsFrom {
        tree: Bytes,
        rev: Bytes,
        paths: Vec<Bytes>,
    },
    IndexTree,
    FetchLocal {
        source: Bytes,
        refspecs: Vec<Bytes>,
        #[serde(default)]
        update_head_ok: bool,
    },
    SourceRefs {
        source: Bytes,
        /// The refs' name prefix; an empty prefix is a bad request.
        prefix: Bytes,
    },
    ListRemotes,
    ListWorktrees,
    AddWorktree {
        dest: Bytes,
        sha: String,
    },
    RemoveWorktree {
        dest: Bytes,
    },
    DeleteBranchIfMerged {
        branch: Bytes,
    },
    ForceDeleteBranch {
        branch: Bytes,
    },
    VerifyObjects {
        tips: Vec<Bytes>,
    },
    Gitlinks {
        #[serde(default = "whole_tree")]
        specs: Vec<Bytes>,
    },
}

impl Operation {
    /// Whether the operation reads the request's repository.
    pub fn needs_repository(&self) -> bool {
        !matches!(
            self,
            Operation::InitRepo { .. }
                | Operation::CloneRepo { .. }
                | Operation::ValidBranchName { .. }
                | Operation::ValidRefName { .. }
        )
    }
}

/// The failure kinds agent6 tells apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// The request is not one this program runs: malformed, another protocol, an unknown
    /// operation or argument, or an operation that needs a repository the request lacks.
    BadRequest,
    /// No checkout holds the request's repository directory.
    NotARepository,
    /// No answer where git would exit nonzero: an unknown revision, a missing object.
    NoAnswer,
    /// The repository's content is refused: a path or name git refuses, or a repository gix cannot open.
    Refused,
    /// Any other failure.
    Failed,
}

/// The failure that ended a request.
#[derive(Debug, Clone, Serialize)]
pub struct ReplyError {
    pub kind: ErrorKind,
    pub message: String,
    /// The index of the operation that failed; null when the request itself was refused.
    pub operation: Option<usize>,
}

/// The one document on stdout: every result in operation order, then the commit-graph hashes
/// this process checked that the request did not name, or the failure that stopped the run.
#[derive(Debug, Serialize)]
pub struct Reply {
    pub results: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checked_graphs: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ReplyError>,
}

/// A refusal of the request as a whole or of operation `operation`.
pub fn bad_request(message: String, operation: Option<usize>) -> ReplyError {
    ReplyError {
        kind: ErrorKind::BadRequest,
        message,
        operation,
    }
}

/// Parse the request: its protocol first, then its fields, then every operation. Nothing runs
/// unless all of them parse.
pub fn parse(input: &[u8]) -> Result<(Request, Vec<Operation>), ReplyError> {
    let value: Value = serde_json::from_slice(input)
        .map_err(|e| bad_request(format!("the request is not JSON: {e}"), None))?;
    let Some(fields) = value.as_object() else {
        return Err(bad_request("the request is not a JSON object".into(), None));
    };
    match fields.get("protocol") {
        Some(Value::Number(n)) if n.as_u64() == Some(PROTOCOL) => {}
        other => {
            let asked = other.map_or_else(|| "none".to_string(), Value::to_string);
            return Err(bad_request(
                format!(
                    "the request speaks protocol {asked}; agent6-gitoxide speaks protocol {PROTOCOL}"
                ),
                None,
            ));
        }
    }
    let request = Request::deserialize(&value)
        .map_err(|e| bad_request(format!("malformed request: {e}"), None))?;
    for hash in &request.checked_graphs {
        gix::ObjectId::from_hex(hash.as_bytes()).map_err(|e| {
            bad_request(
                format!("checked_graphs: {hash:?} is not a hex hash: {e}"),
                None,
            )
        })?;
    }
    let mut operations = Vec::with_capacity(request.operations.len());
    for (index, value) in request.operations.iter().enumerate() {
        let op = Operation::deserialize(value)
            .map_err(|e| bad_request(format!("operation {index}: {e}"), Some(index)))?;
        if op.needs_repository() && request.repository.is_none() {
            return Err(bad_request(
                format!("operation {index} reads a repository, and the request names none"),
                Some(index),
            ));
        }
        operations.push(op);
    }
    Ok((request, operations))
}

/// `head`'s result.
#[derive(Debug, Serialize)]
pub struct Head {
    /// The ref HEAD names; null when detached.
    pub referent: Option<Bytes>,
    /// HEAD's commit; null while unborn.
    pub sha: Option<String>,
}

/// `read_blob`'s result.
#[derive(Debug, Serialize)]
pub struct Blob {
    pub size: u64,
    /// The bytes; null when the size is over `max_bytes`.
    pub data: Option<Bytes>,
}

/// One ref of `refs`.
#[derive(Debug, Serialize)]
pub struct Ref {
    pub name: Bytes,
    /// The object it resolves to; null when it does not resolve.
    pub oid: Option<String>,
    pub symbolic_target: Option<Bytes>,
    /// The object an annotated tag peels to; null for any other ref.
    pub peeled: Option<String>,
}

/// One commit of `log` and `commit_info`.
#[derive(Debug, Serialize)]
pub struct Commit {
    pub sha: String,
    pub parents: Vec<String>,
    pub author: Person,
    pub committer: Person,
    pub message: Bytes,
}

/// One entry of `tree_files`.
#[derive(Debug, Serialize)]
pub struct TreeFile {
    pub path: Bytes,
    /// "file", "symlink" or "submodule".
    pub kind: &'static str,
    pub size: u64,
    /// A symlink's target; null for any other kind.
    pub target: Option<Bytes>,
}

/// One entry of `tree_entries`, and `tree_entry`'s result without the path.
#[derive(Debug, Serialize)]
pub struct TreeEntry {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<Bytes>,
    pub mode: u32,
    pub oid: String,
}

/// One entry of `index_entries`.
#[derive(Debug, Serialize)]
pub struct IndexEntry {
    pub path: Bytes,
    pub mode: u32,
    pub oid: String,
    pub stage: u32,
}

/// One line of `blame`.
#[derive(Debug, Serialize)]
pub struct BlameLine {
    pub line: u32,
    /// The commit the line is blamed on; null for a line `contents` adds.
    pub sha: Option<String>,
    pub original_line: u32,
    pub filename: Bytes,
    pub author: Option<Person>,
}

/// One matching line of `search`.
#[derive(Debug, Serialize)]
pub struct Hit {
    pub path: Bytes,
    pub line: u32,
    pub text: Bytes,
}

/// `search`'s result.
#[derive(Debug, Serialize)]
pub struct Search {
    pub hits: Vec<Hit>,
    /// Whether a limit cut the hits.
    pub truncated: bool,
}

/// One entry of `stash_list`.
#[derive(Debug, Serialize)]
pub struct StashEntry {
    #[serde(rename = "ref")]
    pub reference: String,
    pub sha: String,
    pub subject: Bytes,
}

/// One row of `status`, as `git status --porcelain=v1` prints it.
#[derive(Debug, Serialize)]
pub struct StatusRow {
    /// X: HEAD to index.
    pub index: char,
    /// Y: index to working tree.
    pub worktree: char,
    pub path: Bytes,
    pub orig_path: Option<Bytes>,
}

/// One changed file of `changed_files` and `worktree_changes`.
#[derive(Debug, Serialize)]
pub struct ChangedFile {
    pub path: Bytes,
    pub status: char,
    /// The older path of a rename or copy; null otherwise.
    pub old_path: Option<Bytes>,
    /// Lines added; null for a binary file.
    pub additions: Option<u32>,
    /// Lines deleted; null for a binary file.
    pub deletions: Option<u32>,
}

/// One change of `name_status`.
#[derive(Debug, Serialize)]
pub struct NameStatus {
    pub status: char,
    pub path: Bytes,
    /// The older path of a rename or copy; null otherwise.
    pub old_path: Option<Bytes>,
    /// Rename similarity in percent.
    pub similarity: u32,
}

/// `chain_commit`'s result.
#[derive(Debug, Serialize)]
pub struct ChainCommit {
    pub sha: String,
    pub tree: String,
}

/// `merge_tree`'s result.
#[derive(Debug, Serialize)]
pub struct MergedTree {
    pub tree: String,
    /// Whether a conflict stays unresolved.
    pub conflicted: bool,
    pub paths: Vec<Bytes>,
    /// git's `CONFLICT (...)` lines, one per conflict.
    pub notes: Vec<Bytes>,
}

/// `submodule_status`'s result.
#[derive(Debug, Serialize)]
pub struct SubmoduleStatus {
    pub rows: Vec<StatusRow>,
    pub gitlinks: Vec<Bytes>,
}

/// One ref of `fetch_local` and `source_refs`.
#[derive(Debug, Serialize)]
pub struct NamedId {
    pub name: Bytes,
    pub oid: String,
}

/// One remote of `list_remotes`.
#[derive(Debug, Serialize)]
pub struct Remote {
    pub name: Bytes,
    pub url: Bytes,
}

/// One worktree of `list_worktrees`.
#[derive(Debug, Serialize)]
pub struct Worktree {
    pub path: Bytes,
    /// HEAD's commit; null while unborn.
    pub sha: Option<String>,
    /// The branch HEAD names; null when detached.
    pub branch: Option<Bytes>,
    pub locked: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(operations: &str) -> String {
        format!(
            r#"{{"protocol": 1, "repository": null, "identity": {{"name": null, "email": null}}, "excludes": null, "checked_graphs": [], "operations": {operations}}}"#
        )
    }

    #[test]
    fn bytes_round_trip_every_byte() {
        for raw in [
            vec![],
            vec![0u8],
            vec![0xff, 0xfe, b'a', 0, b'\n'],
            (0..=255).collect::<Vec<u8>>(),
        ] {
            let text = serde_json::to_string(&Bytes(raw.clone())).unwrap();
            assert!(text.is_ascii(), "{text}");
            let back: Bytes = serde_json::from_str(&text).unwrap();
            assert_eq!(back.0, raw);
        }
        assert_eq!(serde_json::to_string(&Bytes(vec![])).unwrap(), r#""""#);
        assert_eq!(
            serde_json::to_string(&Bytes(b"\xffa\0".to_vec())).unwrap(),
            r#""/2EA""#
        );
    }

    #[test]
    fn bytes_refuse_what_is_not_base64() {
        assert!(serde_json::from_str::<Bytes>(r#""not base64!""#).is_err());
        assert!(serde_json::from_str::<Bytes>("12").is_err());
    }

    #[test]
    fn a_request_parses_its_operations() {
        let text = request(
            r#"[{"op": "valid_branch_name", "name": "bWFpbg=="}, {"op": "valid_ref_name", "name": "/w=="}]"#,
        );
        let (request, ops) = parse(text.as_bytes()).unwrap();
        assert_eq!(request.protocol, PROTOCOL);
        assert!(matches!(&ops[0], Operation::ValidBranchName { name } if name.0 == b"main"));
        assert!(matches!(&ops[1], Operation::ValidRefName { name } if name.0 == b"\xff"));
    }

    #[test]
    fn an_unknown_operation_is_a_bad_request_naming_its_index() {
        let text = request(r#"[{"op": "valid_ref_name", "name": ""}, {"op": "push"}]"#);
        let error = parse(text.as_bytes()).unwrap_err();
        assert_eq!(error.kind, ErrorKind::BadRequest);
        assert_eq!(error.operation, Some(1));
        assert!(
            error.message.contains("unknown variant `push`"),
            "{}",
            error.message
        );
    }

    #[test]
    fn an_unknown_argument_is_a_bad_request() {
        let text = request(r#"[{"op": "valid_ref_name", "name": "", "force": true}]"#);
        let error = parse(text.as_bytes()).unwrap_err();
        assert_eq!(
            (error.kind, error.operation),
            (ErrorKind::BadRequest, Some(0))
        );
        assert!(error.message.contains("force"), "{}", error.message);
        let text = request(r#"[{"op": "head", "x": 1}]"#);
        assert_eq!(parse(text.as_bytes()).unwrap_err().operation, Some(0));
    }

    #[test]
    fn another_protocol_names_both_numbers() {
        let text = request("[]").replace(r#""protocol": 1"#, r#""protocol": 2"#);
        let error = parse(text.as_bytes()).unwrap_err();
        assert_eq!((error.kind, error.operation), (ErrorKind::BadRequest, None));
        assert!(
            error.message.contains("protocol 2") && error.message.contains("protocol 1"),
            "{}",
            error.message
        );
    }

    #[test]
    fn a_malformed_request_is_a_bad_request() {
        for text in [
            "",
            "{",
            "[]",
            r#"{"protocol": 1}"#,
            &request("[]").replace(r#""excludes": null, "#, ""),
        ] {
            let error = parse(text.as_bytes()).unwrap_err();
            assert_eq!(
                (error.kind, error.operation),
                (ErrorKind::BadRequest, None),
                "{text}: {}",
                error.message
            );
        }
    }

    #[test]
    fn a_repository_operation_needs_a_repository() {
        let error = parse(request(r#"[{"op": "head"}]"#).as_bytes()).unwrap_err();
        assert_eq!(
            (error.kind, error.operation),
            (ErrorKind::BadRequest, Some(0))
        );
    }

    #[test]
    fn a_failure_after_two_results_keeps_both() {
        let reply = Reply {
            results: vec![Value::Bool(true), Value::Null],
            checked_graphs: None,
            error: Some(ReplyError {
                kind: ErrorKind::NoAnswer,
                message: "HEAD~9: no such commit".into(),
                operation: Some(2),
            }),
        };
        assert_eq!(
            serde_json::to_value(&reply).unwrap(),
            serde_json::json!({"results": [true, null], "error": {"kind": "no_answer", "message": "HEAD~9: no such commit", "operation": 2}})
        );
    }
}
