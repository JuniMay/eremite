//! Keep the saved-state path independent of the test platform and its transport.
use syn::visit::{self, Visit};

/// A disk read must never know about the window's replay mode or its HTTP client.
#[derive(Default)]
struct Boundary {
    /// Methods whose input source must remain identical in every build.
    methods: std::collections::BTreeSet<String>,
    /// Test hooks or alternate input paths discovered in a shared method.
    errors: Vec<String>,
}

impl<'ast> Visit<'ast> for Boundary {
    fn visit_item_mod(&mut self, _: &'ast syn::ItemMod) {
        // The sibling test module is intentionally conditional.
    }

    fn visit_impl_item_fn(&mut self, method: &'ast syn::ImplItemFn) {
        let name = method.sig.ident.to_string();
        if matches!(
            name.as_str(),
            "read_saved" | "decoder" | "load_saved_text" | "inventory" | "tokens"
        ) {
            self.methods.insert(name);
            visit::visit_impl_item_fn(self, method);
        }
    }

    fn visit_attribute(&mut self, attr: &'ast syn::Attribute) {
        if attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr") {
            self.errors.push("conditional compilation".into());
        }
    }

    fn visit_ident(&mut self, ident: &'ast syn::Ident) {
        let id = ident.to_string();
        if matches!(
            id.as_str(),
            "live"
                | "replay_copy"
                | "replay"
                | "simulation"
                | "mock"
                | "SessionText"
                | "set_transcript"
                | "cfg"
                | "include_str"
                | "include_bytes"
        ) {
            self.errors.push(id);
        }
    }
}

/// Inspect syntax so whitespace, comments and wrapped expressions have no effect.
fn inspect(source: &str) -> Boundary {
    let mut boundary = Boundary::default();
    boundary.visit_file(&syn::parse_file(source).expect("Rust source"));
    boundary
}

/// Keep the checks tied to the actual methods, so a rename cannot silently opt out.
#[test]
fn disk_reader_has_one_source() {
    for (source, methods) in [
        (
            include_str!("saved.rs"),
            &["read_saved", "decoder", "load_saved_text"][..],
        ),
        (include_str!("saved/store.rs"), &["tokens", "inventory"][..]),
    ] {
        let boundary = inspect(source);
        assert!(
            boundary.errors.is_empty(),
            "Replay bypasses: {:?}",
            boundary.errors
        );
        assert_eq!(
            boundary.methods,
            methods.iter().map(|s| s.to_string()).collect()
        );
    }
}

/// Reintroduce both old bypasses in memory. The guard must notice each one.
#[test]
fn disk_reader_rejects_simulation_bypasses() {
    for branch in [
        "if self.live.is_none() { return; }",
        "if self.replay_copy.is_some() { return; }",
        "#[cfg(test)] return;",
        "self.reader.set_transcript(sample());",
    ] {
        let source = format!("impl Desktop {{ fn read_saved(&self) {{ {branch} }} }}");
        assert!(!inspect(&source).errors.is_empty(), "accepted {branch}");
    }
}
