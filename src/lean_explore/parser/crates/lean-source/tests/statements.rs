//! What a statement context shows of the scope a declaration stands in.

use lean_source::parse;
use lean_source::statement::statements;

/// The statement of the declaration that a source ends with.
fn last(source: &str) -> String {
    let parsed = parse(source.as_bytes());
    let all = statements(source.as_bytes(), &parsed);
    all.into_iter()
        .flatten()
        .last()
        .expect("a declaration")
        .text
}

/// The `variable` line shown for a theorem below some variables, without the keyword.
fn used(variables: &str, theorem: &str) -> String {
    used_after(&format!("variable {variables}\n"), theorem)
}

fn used_after(scope: &str, theorem: &str) -> String {
    let shown = last(&format!("{scope}{theorem} := foo"));
    let line = shown.lines().find(|line| line.starts_with("variable "));
    line.map_or(String::new(), |line| line["variable ".len()..].to_owned())
}

/// The hints shown for a theorem, as whole lines.
fn hints(scope: &str, theorem: &str) -> Vec<String> {
    let shown = last(&format!("{scope}\n{theorem} := foo"));
    let hints = shown.lines().filter(|line| line.starts_with("-- "));
    hints.map(str::to_owned).collect()
}

const ALSO: &str = "-- Also in scope, applies only where the statement needs it:";

#[test]
fn scope_lines_precede_the_statement() {
    let source = "namespace Foo\nopen  Set   Function\nvariable (a b : Nat)\n/-- Doc. -/\ntheorem t : a = a := rfl\n";
    let expected =
        "namespace Foo\nopen Set Function\nvariable (a : Nat)\n/-- Doc. -/\ntheorem t : a = a";
    assert_eq!(last(source), expected);
    let parsed = parse(source.as_bytes());
    let all = statements(source.as_bytes(), &parsed);
    assert_eq!(all[0].as_ref().unwrap().namespace, "Foo");
}

#[test]
fn a_definition_is_shown_whole_and_a_long_one_is_cut() {
    assert_eq!(last("variable (a : Nat)\ndef f := 1"), "def f := 1");
    assert_eq!(
        last("variable (n m : Nat)\ndef f : Nat := n + m"),
        "variable (n m : Nat)\ndef f : Nat := n + m"
    );
    let long = last(&format!("def f := {}", "é".repeat(7000)));
    assert_eq!(long.chars().count(), 6002);
    assert!(long.ends_with(" …"));
}

#[test]
fn only_variables_that_the_statement_uses_are_shown() {
    let two = "{α β : Type*} [Group α] [Group β] (a : α) (b : β)";
    assert_eq!(
        used(two, "theorem t : a = a"),
        "{α : Type*} [Group α] (a : α)"
    );
    let module = "{R M : Type*} [Ring R] [AddCommGroup M] [Module R M] (r : R)";
    assert_eq!(
        used(module, "theorem t : r = r"),
        "{R : Type*} [Ring R] (r : R)"
    );
    assert_eq!(used(module, "theorem t (m : M) : r • m = r • m"), module);
    assert_eq!(
        used("[Nonempty Nat] (n : Nat)", "theorem t : True"),
        "[Nonempty Nat]"
    );
    let named = "(L : Type*) [Field L] [val : Valued L] [Fintype L]";
    assert_eq!(used(named, "theorem t : val.v = val.v"), named);
    assert_eq!(
        used("{M} [Monoid M]", "theorem t (m : M) : m = m"),
        "{M} [Monoid M]"
    );
}

#[test]
fn a_bound_name_is_not_the_variable() {
    let n = "(n : Nat)";
    assert_eq!(
        used(
            "{α : Type*} (a : α) (n : Nat)",
            "theorem t (a : Nat) : a = n"
        ),
        n
    );
    assert_eq!(
        used("(p : Prop)", "theorem t (p : p → Prop) : True"),
        "(p : Prop)"
    );
    assert_eq!(used(n, "theorem t : (n : Nat) = n"), n);
    assert_eq!(used(n, "theorem t : n = n ∧ (∀ n : Nat, n = n)"), n);
    assert_eq!(used(n, "theorem t : ∀ (n : Fin n), n = n"), n);
    assert_eq!(used(n, "theorem t : ∀ n : Nat, n = n"), "");
    assert_eq!(
        used("{α : Type*} [Field α]", "theorem t (b : α) : g (f α) b = b"),
        "{α : Type*} [Field α]"
    );
    let family = "{ι : Type*} (i : ι) (f : ι → Nat)";
    assert_eq!(
        used(family, "theorem t : ∀ i, f i = f i"),
        "{ι : Type*} (f : ι → Nat)"
    );
    // A name that the type binds is not bound in the body.
    let source = "variable (n : Nat)\ndef f : ∀ n : Nat, Nat := fun _ => n";
    assert!(last(source).starts_with("variable (n : Nat)\n"));
}

#[test]
fn an_instance_does_not_wait_for_the_names_it_binds() {
    let variables = "{ι : Type*} (i n : ι) (G : ι → Type*) [∀ i, Group (G i)] [Finite n]";
    let expected = "{ι : Type*} (G : ι → Type*) [∀ i, Group (G i)]";
    assert_eq!(used(variables, "theorem t : Nonempty (∀ j, G j)"), expected);
    // The colon after a bound name does not make it the name of the instance.
    let typed = "{ι : Type*} {i : ι} (G : ι → Type*) [∀ i : ι, Group (G i)] [Act fun i : ι ↦ G i]";
    let all = typed.replace("{i : ι} ", "");
    assert_eq!(used(typed, "theorem t : Nonempty (∀ j, G j)"), all);
    assert_eq!(used(typed, "theorem t : i = i"), "{ι : Type*} {i : ι}");
    let own = "theorem t [∀ i : ι, Finite (H i)] : i = i";
    assert_eq!(used(typed, own), "{ι : Type*} {i : ι}");
    let pairs = "{i : Nat} (G : Nat → Type) [∀ i j (h : i ≤ j), Act (G j) (G i)]";
    let all = pairs.replace("{i : Nat} ", "");
    assert_eq!(used(pairs, "theorem t : Nonempty (G 0)"), all);
    // It is no assumption on the variable `i` either.
    let theorem = "theorem t : i = i";
    assert_eq!(used(variables, theorem), "{ι : Type*} (i : ι)");
    assert!(hints(&format!("variable {variables}"), theorem).is_empty());
    // Declaring `i` again does not hide the instance from the hints.
    let scope = "variable (G : Nat → Type) (H : Type) [∀ i, Act H (G i)]\nvariable (i : Nat)";
    let shown = hints(scope, "theorem t : Nonempty (G 0)");
    assert_eq!(shown, [format!("{ALSO} (H : Type) [∀ i, Act H (G i)]")]);
}

#[test]
fn a_type_that_binds_many_names_is_read_in_linear_time() {
    // Copying the names bound so far at each of them would take minutes.
    let many: String = (0..200_000).map(|at| format!("(x{at} : Nat) ")).collect();
    let binders = format!("(h : ∀ {many}, True)");
    assert_eq!(used(&binders, "theorem t : True"), "");
    let shown = last(&format!(
        "variable (n : Nat)\ntheorem t {many} : x0 = n := foo"
    ));
    assert!(shown.starts_with("variable (n : Nat)\n"));
}

#[test]
fn include_and_omit() {
    let scope = "variable {α : Type*} (a b : α) (h : a = b)\n";
    let include = format!("{scope}include h\n");
    let all = "{α : Type*} (a b : α) (h : a = b)";
    assert_eq!(used_after(&include, "theorem t : True"), all);
    assert_eq!(
        used_after(&format!("{include}omit h\n"), "theorem t : True"),
        ""
    );
    assert_eq!(
        used_after(&format!("{include}omit h\ninclude h\n"), "theorem t : True"),
        all
    );
    assert_eq!(
        used_after(&format!("{include}omit h in\n"), "theorem t : True"),
        ""
    );
    let after = format!("{include}omit h in\ntheorem s : True := foo\n");
    assert_eq!(used_after(&after, "theorem t : True"), all);
}

#[test]
fn omit_selects_instances_by_name_or_by_type() {
    let used = |scope: &str| used_after(&format!("{scope}\n"), "theorem t : True");
    assert_eq!(used("variable [i : C] [j : C]\nomit [i : C]"), "[j : C]");
    assert_eq!(
        used("variable [i : C]\nomit [C]\nvariable [j : C]"),
        "[j : C]"
    );
    assert_eq!(used("variable [i : C] [D  E]\nomit [D E] i"), "");
    assert_eq!(used("variable [i : C]\ninclude i\nomit [C]"), "");
    assert_eq!(used("variable [i : C]\nomit [C]\ninclude i"), "[i : C]");
    // Parentheses that group nothing are ignored, and only those.
    assert_eq!(
        used("variable [P (fun x ↦ x ∈ I)]\nomit [P fun x ↦ x ∈ I]"),
        ""
    );
    assert_eq!(
        used("variable [Tag (1 + (2 * 3))] [Tag ((1 + 2) * 3)]\nomit [Tag (1 + (2 * 3))]"),
        "[Tag ((1 + 2) * 3)]"
    );
    assert_eq!(
        used("variable [a : Inhabited I] [b : Inhabited (I)]\nomit [Inhabited I]"),
        ""
    );
    assert_eq!(
        used("variable [K \"(ident)\"]\nomit [K \"ident\"]"),
        "[K \"(ident)\"]"
    );
}

#[test]
fn redeclared_variables() {
    let all = "theorem t : f α β R S a b";
    assert_eq!(
        used("{α β : Type*} (α : Type u)", all),
        "{β : Type*} (α : Type u)"
    );
    assert_eq!(
        used("{α : Type*} [Group α] (α : Type u)", all),
        "[Group α] (α : Type u)"
    );
    assert_eq!(
        used("{R S : Type*} [Ring R] (R)", all),
        "{S : Type*} (R : Type*) [Ring R]"
    );
    assert_eq!(used("{a : X} {b : Y} (b)", all), "{a : X} (b : Y)");
    assert_eq!(used("{a b : X} (a b)", all), "(a b : X)");
    assert_eq!(used("⦃a b : X⦄ (h : g \")\" = \": a\")", all), "⦃a b : X⦄");
}

#[test]
fn sections_namespaces_and_mutual_blocks_end() {
    let shown = "theorem t : f a b";
    assert_eq!(
        used_after("variable (a : N)\nsection\nvariable (b : N)\nend\n", shown),
        "(a : N)"
    );
    assert_eq!(
        used_after("namespace A.B\nvariable (a : N)\nend A.B\n", shown),
        ""
    );
    assert_eq!(
        used_after("namespace C.D\nvariable (a : N)\nend D\n", shown),
        ""
    );
    let commented =
        "variable (a : N)\nsection\nvariable (b : N)\nnamespace /- note -/ A.B\nend A.B\n";
    assert_eq!(used_after(commented, shown), "(a : N) (b : N)");
    let block = "variable (h : True)\ninclude h in\nmutual\ntheorem a : True := foo\ntheorem b : True := foo\nend\ntheorem c : True := foo\n";
    let parsed = parse(block.as_bytes());
    let found = statements(block.as_bytes(), &parsed);
    let with_h: Vec<bool> = found
        .iter()
        .flatten()
        .map(|s| s.text.contains("variable (h"))
        .collect();
    assert_eq!(with_h, [true, true, false]);
}

#[test]
fn commands_that_wrap_the_next_one() {
    let open = "open A in\nset_option maxHeartbeats 100 in\ntheorem t : True := foo\n";
    assert!(last(open).starts_with("open A\n"));
    assert_eq!(
        last(&format!("{open}theorem u : True := foo")),
        "theorem u : True"
    );
    let option = "set_option maxHeartbeats 100 in\nopen Nat\ntheorem t : True := foo";
    assert_eq!(last(option), "theorem t : True");
    let include = "variable (n : Nat)\ninclude n in\nopen Nat\ntheorem t : True := foo";
    assert_eq!(last(include), "theorem t : True");
}

#[test]
fn assumptions_on_variables_that_are_not_named() {
    let joins = "variable {F α β : Type*} [SemilatticeSup α] [SemilatticeSup β] [FunLike F α β] [SupHomClass F α β]";
    let found = hints(
        joins,
        "theorem t (f : F) (s t : Set α) : f '' (s ⊻ t) = f '' s ⊻ f '' t",
    );
    assert_eq!(
        found,
        [format!(
            "{ALSO} {{β : Type*}} [SemilatticeSup β] [FunLike F α β] [SupHomClass F α β]"
        )]
    );
    let angle = "variable {V P : Type*} [NormedAddCommGroup V] [MetricSpace P] [NormedAddTorsor V P] {W : Type*} [AddCommGroup W]";
    let found = hints(angle, "theorem t (a b c : P) : ∠ a b c = ∠ c b a");
    assert_eq!(
        found,
        [format!(
            "{ALSO} {{V : Type*}} [NormedAddCommGroup V] [NormedAddTorsor V P]"
        )]
    );
    let manifold = "variable {𝕜 E H M E' H' : Type*} [NormedSpace 𝕜 E] {I : ModelWithCorners 𝕜 E H} [ChartedSpace H M] {I' : ModelWithCorners 𝕜 E' H'}";
    let found = hints(manifold, "theorem t {f : M → 𝕜} : MDiff f");
    assert!(
        found[0].contains("{I : ModelWithCorners 𝕜 E H}")
            && found[0].contains("[ChartedSpace H M]")
    );
    assert!(!found[0].contains("E'"));
}

#[test]
fn when_there_is_nothing_to_point_out() {
    let module = "variable {R M : Type*} [Ring R] [AddCommGroup M] [Module R M]";
    let (complete, partial) = (
        "theorem t (r : R) (m : M) : r • m = m",
        "theorem t (m : M) : m = m",
    );
    assert!(hints(module, complete).is_empty());
    assert_eq!(hints(module, partial).len(), 1);
    assert!(hints(&format!("{module}\nomit [Module R M]"), partial).is_empty());
    // `[NormedSpace 𝕜 E]` is about the first `E`, not the second.
    let shadowed = "variable {𝕜 E : Type*} [NormedField 𝕜] [NormedSpace 𝕜 E] {E : Type*} [Norm E]";
    assert!(hints(shadowed, "theorem t (x : E) : x = x").is_empty());
}

#[test]
fn listed_assumptions_are_few_and_different() {
    let twice = "variable {P : Type*} {V : Type*} [AddTorsor V P] {V : Type*} [AddTorsor V P]";
    let found = hints(twice, "theorem t (p : P) : p = p");
    assert_eq!(found[0].matches("[AddTorsor V P]").count(), 1);
    let many: String = (0..30)
        .map(|i| format!(" {{R{i} : Type*}} [Ring R{i}] [Module R{i} M]"))
        .collect();
    let found = hints(
        &format!("variable {{M : Type*}}{many}"),
        "theorem t (m : M) : m = m",
    );
    assert_eq!(found[0].matches(['[', '{']).count(), 32);
}

#[test]
fn local_notation() {
    let m = "local notation3 \"m\" => (card α / 2 : ℕ)";
    let a = "local notation3 \"a\" => (card α - m : ℕ)";
    let shorthand = |line: &str| format!("-- Shorthand in this file: {line}");
    let both = format!("{m}\n{a}");
    // `a` is explained, and so is the `m` that it is made of.
    assert_eq!(
        hints(&both, "theorem t : a + 1 ≤ 4"),
        [shorthand(m), shorthand(a)]
    );
    assert!(hints(&both, "theorem t : max a' x.m = 0").is_empty());
    assert!(hints(&both, "/-- This is a lemma. -/\ntheorem t : 1 = 1 /- m -/").is_empty());
    assert!(hints(&format!("section\n{m}\nend"), "theorem t : m = m").is_empty());
    for prefix in ["/-- The size. -/ ", "@[inherit_doc] "] {
        assert_eq!(
            hints(&format!("{prefix}{m}"), "theorem t : m = m").len(),
            1,
            "{prefix}"
        );
    }
    let inner = "variable {𝕜 E G : Type*} [RCLike 𝕜] [Group G] {x : G} [InnerProductSpace 𝕜 E]\nlocal notation \"⟪\" x \", \" y \"⟫\" => inner 𝕜 x y";
    let found = hints(inner, "theorem t (v w : E) : ⟪v, w⟫ = 0");
    assert_eq!(
        found[1],
        format!("{ALSO} {{𝕜 : Type*}} [RCLike 𝕜] [InnerProductSpace 𝕜 E]")
    );
}

#[test]
fn a_string_does_not_let_a_hint_out_of_its_comment() {
    let scope = "variable {F α β : Type*} [Tag β \"x\ny\" F]";
    let found = hints(scope, "theorem t (f : F) (a : α) : f a = f a");
    assert_eq!(found, [format!("{ALSO} {{β : Type*}} [Tag β \"x y\" F]")]);
}

#[test]
fn malformed_source_ends_quietly() {
    for source in [
        "variable\ninclude\nomit\nend\nend\ntheorem t : f (a := foo",
        "variable (x : \"\ntheorem t : fun ⟨a, b := foo",
        "omit [\nvariable [⦄ ⦃ (\ntheorem t : x) := foo",
    ] {
        statements(source.as_bytes(), &parse(source.as_bytes()));
    }
    let deep = format!(
        "variable (a : N)\ntheorem t : {}a{} := foo",
        "(".repeat(20000),
        ")".repeat(20000)
    );
    statements(deep.as_bytes(), &parse(deep.as_bytes()));
}

#[test]
fn many_scopes_in_one_file() {
    // Each declaration has a scope of its own. They are not kept.
    let lines = (0..500).map(|i| format!("variable (x{i} : Nat)\ndef f{i} := x{i}\n"));
    let source: String = lines.collect();
    assert_eq!(last(&source), "variable (x499 : Nat)\ndef f499 := x499");
}

#[test]
fn a_very_long_type_is_compared_as_written() {
    let nested = format!("[C {}Nat{}]", "(".repeat(50_000), ")".repeat(50_000));
    let scope = format!("variable {nested}\nomit {nested}\n");
    assert_eq!(used_after(&scope, "theorem t : True"), "");
}
