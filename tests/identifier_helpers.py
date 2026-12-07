import string

WORDS = ("citation", "Appendix", "référence", "本文", "article", "previous", "study")


def surrounding_text(rng, identifier):
    before = " ".join(rng.choices(WORDS, k=rng.randrange(1, 8)))
    after = " ".join(rng.choices(WORDS, k=rng.randrange(1, 8)))
    return f"{before}\n({identifier}).\n{after}"


def isbn_cases(rng, kind):
    """Generate checksums independently of CiteWright's ISBN extraction."""
    for _ in range(300):
        group = "".join(rng.choices(string.digits, k=8))
        if kind == "isbn10":
            body = "0" + group
            check = sum(i * int(digit) for i, digit in enumerate(body, start=1)) % 11
            yield body + ("X" if check == 10 else str(check))
        else:
            prefix = "9791" if kind == "isbn13-979" else "9780"
            body = prefix + group
            check = -sum(int(digit) * weight for digit, weight in zip(body, [1, 3] * 6)) % 10
            yield body + str(check)


def hyphenate(isbn):
    isbn10 = isbn[-10:]
    groups = [isbn10[0], isbn10[1:4], isbn10[4:9], isbn10[9]]
    if len(isbn) == 13:
        groups.insert(0, isbn[:3])
    return "-".join(groups)
