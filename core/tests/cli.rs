//! Exercise the standalone runner without a checkpoint or GPU load.

use std::process::{Command, Output};

/// Runs the CLI with the supplied arguments and captures both streams.
fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_eremite"))
        .args(args)
        .output()
        .expect("run eremite")
}

/// Help succeeds without a model. Missing inputs remain syntax errors.
#[test]
fn help_and_usage() {
    for flag in ["-h", "--help"] {
        let out = cli(&[flag]);
        assert!(out.status.success());
        let help = String::from_utf8(out.stdout).unwrap();
        for option in [
            "--temperature",
            "--features-fd",
            "--ced",
            "--lookup",
            "--gpu-memory-limit-margin",
        ] {
            assert!(help.contains(option), "{option} missing from help");
        }
    }
    for args in [&[][..], &["-m", "unused"], &["-p", "hi"], &["--unknown"]] {
        let out = cli(args);
        assert_eq!(out.status.code(), Some(2));
        assert!(!out.stderr.is_empty());
    }
}

/// Supplying an external expert path must fail before the CLI opens the model.
#[test]
fn rejects_external_expert_paths() {
    let output = cli(&["-m", "unused", "--experts", "unused", "-p", "test"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("--experts"));
}

/// Invalid option values report the actual limits before opening a checkpoint.
#[test]
fn cli_options_report_valid_ranges() {
    for (flag, value, range) in [
        ("--memory", "2000", "[0, 1024]"),
        ("--top-p", "2", "[0, 1]"),
        ("--gpu-timeout", "-1", "[0, infinity)"),
        ("--reserve", "1.99", "[2, 1024]"),
        ("--ced", "127", "128 to 1048576"),
        ("--lookup", "16", "1 to 15"),
    ] {
        let out = cli(&["-m", "unused", flag, value, "-p", "hi"]);
        let error = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{error}");
        assert!(
            error.contains(range),
            "{flag} should report {range}, got {error}"
        );
    }
}
