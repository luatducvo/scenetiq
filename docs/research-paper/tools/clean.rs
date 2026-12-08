use std::env;
use std::fs;
use std::path::{Path, PathBuf};

struct Outcome {
    removed: usize,
    skipped: Vec<PathBuf>,
}

fn clear(dir: &Path, keep: &Path, outcome: &mut Outcome) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            clear(&path, keep, outcome);
            let _ = fs::remove_dir(&path);
        } else if path == keep {
            outcome.skipped.push(path);
        } else if fs::remove_file(&path).is_ok() {
            outcome.removed += 1;
        } else {
            outcome.skipped.push(path);
        }
    }
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let wanted: Vec<String> = env::args().skip(1).collect();
    let targets: Vec<&str> = if wanted.is_empty() {
        vec!["book", "target"]
    } else {
        wanted.iter().map(String::as_str).collect()
    };
    let keep = env::current_exe().unwrap_or_default();
    for name in targets {
        if name != "book" && name != "target" {
            eprintln!("unknown cache {name:?}: use book or target");
            std::process::exit(2);
        }
        let dir = root.join(name);
        if !dir.exists() {
            println!("{name}: already clean");
            continue;
        }
        let mut outcome = Outcome {
            removed: 0,
            skipped: Vec::new(),
        };
        clear(&dir, &keep, &mut outcome);
        let _ = fs::remove_dir(&dir);
        println!("{name}: removed {} files", outcome.removed);
        for path in &outcome.skipped {
            println!("  kept {} (in use)", path.display());
        }
    }
}
