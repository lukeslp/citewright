import random
from pathlib import Path

EXTENSIONS = (".PDF", ".txt", ".MD", ".DOCX", ".py")
FRAGMENTS = (
    "", " ", "... ", "José", "Łódź", "山田", "Αλέξανδρος", "🙂", "🎓",
    "../chapter", r"..\appendix", "\x00\x01\t\r\n\x1f\x7f", "'\"quoted\"'",
    "papers" * 80, "word " * 100, "CON", "LPT1",
)


def metadata_cases(seed):
    rng = random.Random(seed)
    for index in range(300):
        original = Path("Download 17" + rng.choice(EXTENSIONS))
        author = rng.choice(("", "Müller, Alice", "José Ng", "Jean " + rng.choice(FRAGMENTS)))
        year = rng.choice(("", "1999", " 2020 ", "12345", "../2021", "👩‍🔬", "20\x000"))
        title = " ".join(rng.choices(FRAGMENTS, k=rng.randrange(1, 6)))
        # Supply a usable title when adversarial author text may clean to empty.
        if author.startswith("Jean "):
            title = "Research " + title
        elif index % 5 == 0:
            title = ""
        yield original, author, year, title
