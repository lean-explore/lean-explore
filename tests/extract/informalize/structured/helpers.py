"""A fake model that rewrites, and the answers it gives."""

DESCRIPTION = (
    "**Dense orbits.** Let $X$ be a compact metric space and let $T$ be a "
    "homeomorphism of $X$. "
    + " ".join(["Suppose that the homeomorphism is minimal."] * 15)
)
"""A present description of more than eighty words."""

DRAFT = """<sheet>
R1 :: $X$ is a compact metric space
</sheet>
<entry 1>
<title>Dense orbits.</title>
<statement>Every orbit of the homeomorphism $T$ is dense: $$\\overline{O(x)}=X.$$
</statement>
<in_statement>R3</in_statement>
<in_notation>R1</in_notation>
<notation>
$X$ :: compact metric space.
T :: homeomorphism of $X$ with
$$T^2=T$$
</notation>
<hypotheses>
Minimality :: R2 :: The homeomorphism $T$ is minimal.
</hypotheses>
</entry>"""

REWRITTEN = """**Dense orbits.** Every orbit of the homeomorphism $T$ is dense: \
$$\\overline{O(x)}=X.$$

**Notation**

- $X$: compact metric space
- $T$: homeomorphism of $X$ with $$T^2=T$$

**Hypotheses**

- The homeomorphism $T$ is minimal."""

FAULT = "WRONG | minimal | [Minimal T] | it is not"


class FakeRewriter:
    """Answers each kind of request from a list, the last answer for ever."""

    def __init__(self, **answers: list[str | None]):
        """Set the answers to ``write``, ``check``, ``compare`` and ``repair``."""
        self.answers = {
            "write": [DRAFT],
            "check": ["NONE"],
            "compare": ["same"],
            "repair": ["<same/>"],
        } | answers
        self.prompts: list[tuple[str, str]] = []

    @property
    def asked(self) -> list[str]:
        """The kinds of request, in order."""
        return [kind for kind, _ in self.prompts]

    async def generate(self, prompt: str) -> str | None:
        """Answer one request."""
        kind = "write"
        if "FIRST:\n" in prompt:
            kind = "compare"
        elif prompt.startswith("A description of an entry"):
            kind = "check"
        elif "# The filled sheet" in prompt:
            kind = "repair"
        self.prompts.append((kind, prompt))
        answers = self.answers[kind]
        return answers.pop(0) if len(answers) > 1 else answers[0]
