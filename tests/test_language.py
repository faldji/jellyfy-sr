from __future__ import annotations

from jellyfy_sr.jellyfin.language import country_code, detect_language


def test_tells_french_and_english_rap_apart() -> None:
    french = "J'suis dans le bloc avec mes gars, tu sais que moi je fais pas ça pour les autres\n" * 3
    english = "I got the money and you know that my team is with me, we don't like what you do\n" * 3
    assert detect_language(french) == "fr"
    assert detect_language(english) == "en"


def test_stays_undecided_on_little_or_mixed_text() -> None:
    assert detect_language("Skrrt skrrt, yeah yeah") is None
    assert detect_language("the you and my with the you\nje tu les des pas que moi\n" * 3) is None


def test_reads_the_country_from_jellyfin_places() -> None:
    assert country_code(["Detroit, Michigan, USA"]) == "US"
    assert country_code(["Sevran", "France"]) == "FR"
    assert country_code(["Flatbush"]) is None
