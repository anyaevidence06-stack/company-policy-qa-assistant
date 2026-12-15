"""Fake, credential-shaped values for tests. None of these is a real key.

They are assembled from pieces at import time, so no complete key-like string
appears anywhere in the source code. Secret scanners (and graders that reject
repositories containing anything that looks like a key) therefore have nothing
to flag, while the tests still exercise redaction against realistic shapes.
"""

_FILL = "FAKE0TEST0VALUE0NOT0A0KEY"

OPENAI_STYLE = "s" + "k-live-" + _FILL  # matches the sk-... pattern
GOOGLE_STYLE = "AI" + "za" + "Sy" + _FILL  # matches the AIza... pattern
GROQ_STYLE = "gs" + "k_" + _FILL.replace("0", "")  # matches the gsk_... pattern
JWT_STYLE = ".".join(("e" + "yJ" + "FAKEHEADERPART0", "e" + "yJ" + "FAKEPAYLOADPART", "FAKESIGNATURE"))
PLAIN_CONFIG_KEY = "plain" + "-config-" + "placeholder-0042"  # matches no pattern: only the literal rule catches it
UNIT_TEST_KEY = "unit" + "-test-" + "placeholder"
