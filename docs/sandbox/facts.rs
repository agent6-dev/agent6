//! Runs the assumptions of StdFacts.lean on the real std: every path over `/`, `.`, `a`, `b` up to a length.
//! Build with `rustc -O facts.rs`. A failed case panics with its inputs, so the exit code is not zero.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// Every string over the four characters with at most `max` of them.
fn texts(max: usize) -> Vec<String> {
    let mut all = vec![String::new()];
    let mut from = 0;
    for _ in 0..max {
        let to = all.len();
        for i in from..to {
            for c in ['/', '.', 'a', 'b'] {
                all.push(format!("{}{c}", all[i]));
            }
        }
        from = to;
    }
    all
}

/// The items that `next` gives until `None`, as `YieldsAll` in the Lean file.
fn items<I: Iterator>(mut it: I) -> Vec<I::Item> {
    let mut all = Vec::new();
    while let Some(x) = it.next() {
        all.push(x);
    }
    all
}

fn components(path: &Path) -> Vec<&OsStr> {
    items(path.iter())
}

fn strip_prefix_components(texts: &[String]) -> u64 {
    let mut cases = 0;
    for (path, base) in pairs(texts, texts) {
        let (all, front) = (components(path), components(base));
        if all.starts_with(&front) {
            let rest = path.strip_prefix(base).ok().map(components);
            assert_eq!(rest.as_deref(), Some(&all[front.len()..]), "{path:?} {base:?}");
            cases += 1;
        }
    }
    cases
}

fn from_iter_components(texts: &[String], short: &[String]) -> u64 {
    let mut cases = 0;
    for (q, p) in pairs(texts, short) {
        for cut in 1..=q.iter().count() {
            let rest = q.iter().skip(cut);
            let buf: PathBuf = p.iter().chain(rest.clone()).collect();
            let want = [components(p), items(rest)].concat();
            assert_eq!(components(&buf), want, "{p:?} {q:?} {cut}");
            cases += 1;
        }
    }
    cases
}

fn path_buf_eq_components(texts: &[String]) -> u64 {
    let bufs: Vec<PathBuf> = texts.iter().map(PathBuf::from).collect();
    let mut cases = 0;
    for a in &bufs {
        for b in &bufs {
            if a == b {
                assert_eq!(components(a), components(b), "{a:?} {b:?}");
                cases += 1;
            }
        }
    }
    cases
}

/// For two path iterators, as the launcher chains them, and for two slice iterators.
fn chain_yields(short: &[String]) -> u64 {
    let mut cases = 0;
    for (a, b) in pairs(short, short) {
        let want = [components(a), components(b)].concat();
        assert_eq!(items(a.iter().chain(b)), want, "{a:?} {b:?}");
        cases += 1;
    }
    let numbers: Vec<usize> = (0..24).collect();
    for i in 0..=numbers.len() {
        for j in i..=numbers.len() {
            let got = items(numbers[..i].iter().chain(&numbers[i..j]));
            assert_eq!(got, items(numbers[..j].iter()), "{i} {j}");
            cases += 1;
        }
    }
    cases
}

fn path_into_iter(texts: &[String]) -> u64 {
    for text in texts {
        let path = Path::new(text);
        assert_eq!(items(path.into_iter()), components(path), "{path:?}");
    }
    texts.len() as u64
}

/// The same bytes at the same address.
fn same(a: &Path, b: &Path) -> bool {
    std::ptr::eq(a, b)
}

fn path_buf_as_ref(texts: &[String]) -> u64 {
    for text in texts {
        let buf = PathBuf::from(text);
        assert!(same(<PathBuf as AsRef<Path>>::as_ref(&buf), &*buf), "{:?}", buf);
    }
    texts.len() as u64
}

/// For the three types that the generated code uses it with.
fn ref_as_ref(texts: &[String]) -> u64 {
    fn check<T: AsRef<Path> + ?Sized>(x: &T) {
        assert!(same(<&T as AsRef<Path>>::as_ref(&x), <T as AsRef<Path>>::as_ref(x)));
    }
    for text in texts {
        check(&PathBuf::from(text));
        check(Path::new(text));
        check(OsStr::new(text));
    }
    3 * texts.len() as u64
}

/// An iterator that writes only `next`, so that `any` is the default one.
#[derive(Clone)]
struct OnlyNext<'a>(std::slice::Iter<'a, bool>);

impl Iterator for OnlyNext<'_> {
    type Item = bool;
    fn next(&mut self) -> Option<bool> {
        self.0.next().copied()
    }
}

/// `any` against one turn of the loop followed by `any`: the answer, the calls of the test and what is left.
fn one_turn<I: Iterator + Clone>(it: I, test: impl Fn(&I::Item) -> bool)
where
    I::Item: PartialEq + std::fmt::Debug,
{
    let run = |turn: bool| {
        let (mut it, mut seen) = (it.clone(), Vec::new());
        let mut f = |x: I::Item| {
            let found = test(&x);
            seen.push(x);
            found
        };
        let found = if turn {
            match it.next() {
                None => false,
                Some(x) => f(x) || it.any(&mut f),
            }
        } else {
            it.any(&mut f)
        };
        (found, seen, items(it))
    };
    assert_eq!(run(false), run(true));
}

/// For every list of answers up to 12, and for the set of protected paths with the launcher's two tests.
fn any_unfold(few: &[String]) -> u64 {
    let mut cases = 0;
    for len in 0..=12 {
        for bits in 0..1u32 << len {
            let answers: Vec<bool> = (0..len).map(|i| bits >> i & 1 == 1).collect();
            one_turn(OnlyNext(answers.iter()), |x| *x);
            cases += 1;
        }
    }
    let paths: Vec<PathBuf> = few.iter().map(PathBuf::from).collect();
    for a in &paths {
        for b in &paths {
            let set: HashSet<PathBuf> = [a.clone(), b.clone()].into();
            for path in &paths {
                one_turn(set.iter(), |prot| path.starts_with(prot));
                one_turn(set.iter(), |prot| prot.starts_with(path));
                cases += 2;
            }
        }
    }
    cases
}

fn vec_into_iter(texts: &[String]) -> u64 {
    let mut cases = 0;
    for len in 0..=texts.len().min(1024) {
        let v = texts[..len].to_vec();
        let it = (&v).into_iter();
        assert!(std::ptr::eq(it.as_slice(), v.as_slice()), "{}", len);
        assert!(items(it).into_iter().eq(texts[..len].iter()), "{}", len);
        cases += 1;
    }
    cases
}

/// For arrays of `N` texts, taken from every place in the list.
fn array_of<const N: usize>(texts: &[String]) -> u64 {
    let mut cases = 0;
    for window in texts.windows(N.max(1)) {
        let array: [&str; N] = std::array::from_fn(|i| window[i].as_str());
        assert!(items(IntoIterator::into_iter(array)).into_iter().eq(window[..N].iter()), "{:?}", window);
        cases += 1;
    }
    cases
}

/// For no text, one text, and the three lengths of the launcher's lists.
fn array_into_iter(texts: &[String]) -> u64 {
    array_of::<0>(texts) + array_of::<1>(texts) + array_of::<5>(texts) + array_of::<6>(texts)
        + array_of::<7>(texts)
}

fn split_first_parts(texts: &[String]) -> u64 {
    let mut cases = 0;
    for i in 0..=texts.len() {
        for j in i..=texts.len() {
            match texts[i..j].split_first() {
                None => assert_eq!(i, j),
                Some((x, rest)) => {
                    assert!(i < j && x == &texts[i] && rest == &texts[i + 1..j], "{} {}", i, j);
                }
            }
            cases += 1;
        }
    }
    cases
}

fn vec_extend_vec(texts: &[String]) -> u64 {
    let mut cases = 0;
    for i in 0..=texts.len() {
        for j in i..=texts.len() {
            let mut a = texts[..i].to_vec();
            a.extend(texts[i..j].to_vec());
            assert_eq!(a, texts[..j], "{} {}", i, j);
            cases += 1;
        }
    }
    cases
}

fn pairs<'a>(a: &'a [String], b: &'a [String]) -> impl Iterator<Item = (&'a Path, &'a Path)> {
    a.iter().flat_map(move |x| b.iter().map(move |y| (Path::new(x), Path::new(y))))
}

fn main() {
    let (long, short, few) = (texts(6), texts(4), texts(2));
    let report = |fact: &str, cases: u64| {
        assert!(cases > 0, "{}: no case", fact);
        println!("{fact}: {cases} cases hold");
    };
    report("any_unfold", any_unfold(&few));
    report("array_into_iter", array_into_iter(&long));
    report("chain_yields", chain_yields(&short));
    report("from_iter_components", from_iter_components(&long, &short));
    report("path_buf_as_ref", path_buf_as_ref(&long));
    report("path_buf_eq_components", path_buf_eq_components(&long));
    report("path_into_iter", path_into_iter(&long));
    report("ref_as_ref", ref_as_ref(&long));
    report("split_first_parts", split_first_parts(&short));
    report("strip_prefix_components", strip_prefix_components(&long));
    report("vec_extend_vec", vec_extend_vec(&texts(3)));
    report("vec_into_iter", vec_into_iter(&long));
}
