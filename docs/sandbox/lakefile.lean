import Lake
open Lake DSL

require aeneas from git
  "https://github.com/AeneasVerif/aeneas.git" @ "ab0f2177190919e93e9ad19ede397c239ab229eb" / "backends/lean"

package jailproof

@[default_target] lean_lib Launcher
