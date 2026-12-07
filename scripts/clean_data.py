"""
Clean raw Bluesky financial posts for use with FinBERT inference.

Input:  data/raw_stream.csv
Output: data/stream.csv
"""

import os
import re
from typing import Any

import pandas as pd
import yaml


def load_params() -> dict[str, Any]:
    """
    Read the ``clean`` section of ``params.yaml``.

    Returns
    -------
    dict[str, Any]
        Parameters ``data_dir``, ``min_words`` and ``max_words``.

    Raises
    ------
    FileNotFoundError
        If ``params.yaml`` is not in the current working directory.
    KeyError
        If ``params.yaml`` has no ``clean`` section.
    """
    with open("params.yaml") as f:
        return yaml.safe_load(f)["clean"]


# Only keep posts that contain financial keywords to filter out noise
FINANCIAL_KEYWORDS = {
    "stock",
    "stocks",
    "market",
    "markets",
    "share",
    "shares",
    "equity",
    "earnings",
    "revenue",
    "profit",
    "loss",
    "dividend",
    "ipo",
    "nasdaq",
    "nyse",
    "s&p",
    "dow",
    "trading",
    "investor",
    "investing",
    "portfolio",
    "fund",
    "etf",
    "bond",
    "bonds",
    "crypto",
    "bitcoin",
    "interest rate",
    "inflation",
    "gdp",
    "fed",
    "central bank",
    "quarter",
    "fiscal",
    "valuation",
    "bull",
    "bear",
    "rally",
    "selloff",
    "buyback",
}


def strip_emojis(text: str) -> str:
    """
    Replace non-ASCII characters, such as emojis, with a space.

    Parameters
    ----------
    text : str
        Text to clean.

    Returns
    -------
    str
        The text with every run of non-ASCII characters replaced by a space.
    """
    return re.sub(r"[^\x00-\x7F]+", " ", text)


def strip_urls(text: str) -> str:
    """
    Remove URLs starting with ``http://``, ``https://`` or ``www.``.

    Parameters
    ----------
    text : str
        Text to clean.

    Returns
    -------
    str
        The text without URLs.
    """
    return re.sub(r"https?://\S+|www\.\S+", "", text)


def strip_mentions(text: str) -> str:
    """
    Remove user mentions such as ``@username``.

    Parameters
    ----------
    text : str
        Text to clean.

    Returns
    -------
    str
        The text without mentions.
    """
    return re.sub(r"@\w+", "", text)


def strip_hashtag_symbols(text: str) -> str:
    """
    Remove the ``#`` from hashtags but keep the word (``#stocks`` -> ``stocks``).

    Parameters
    ----------
    text : str
        Text to clean.

    Returns
    -------
    str
        The text with hashtag symbols removed.
    """
    return re.sub(r"#(\w+)", r"\1", text)


def normalize_whitespace(text: str) -> str:
    """
    Collapse runs of whitespace into single spaces and trim both ends.

    Parameters
    ----------
    text : str
        Text to clean.

    Returns
    -------
    str
        The text with normalized whitespace.
    """
    return re.sub(r"\s+", " ", text).strip()


def has_financial_keyword(text: str) -> bool:
    """
    Check whether a text mentions at least one financial keyword.

    The match is case-insensitive and also matches keywords inside longer
    words (for example ``"stock"`` in ``"stockholders"``).

    Parameters
    ----------
    text : str
        Text to check.

    Returns
    -------
    bool
        True if any keyword in ``FINANCIAL_KEYWORDS`` appears in the text.
    """
    lower = text.lower()
    return any(kw in lower for kw in FINANCIAL_KEYWORDS)


def clean(text: str) -> str:
    """
    Apply all cleaning steps to one post.

    Removes URLs, mentions, hashtag symbols and non-ASCII characters, then
    normalizes whitespace.

    Parameters
    ----------
    text : str
        Raw social media post.

    Returns
    -------
    str
        The cleaned post.
    """
    text = strip_urls(text)
    text = strip_mentions(text)
    text = strip_hashtag_symbols(text)
    text = strip_emojis(text)
    text = normalize_whitespace(text)
    return text


def clean_stream() -> None:
    """
    Clean the raw Bluesky posts and save the result for monitoring.

    Reads ``<data_dir>/raw_stream.csv``, cleans every post, drops duplicates
    and posts shorter than ``min_words`` words, truncates posts to
    ``max_words`` words, keeps only posts with a financial keyword, and writes
    the result to ``<data_dir>/stream.csv``.

    Raises
    ------
    FileNotFoundError
        If ``raw_stream.csv`` does not exist.
    KeyError
        If the raw file has no ``text`` column.
    """
    params = load_params()
    min_words = params["min_words"]
    max_words = params["max_words"]
    data_dir = params["data_dir"]
    raw_path = os.path.join(data_dir, "raw_stream.csv")
    output_path = os.path.join(data_dir, "stream.csv")

    df = pd.read_csv(raw_path)
    print(f"Raw posts: {len(df)}")

    # clean the posts
    df["text"] = df["text"].astype(str).apply(clean)

    # drop duplicates
    df = df.drop_duplicates(subset="text")

    # drop too short posts
    df = df[df["text"].apply(lambda t: len(t.split()) >= min_words)]

    # truncate too long posts (FinBERT's max token limit is 512)
    df["text"] = df["text"].apply(lambda t: " ".join(t.split()[:max_words]))

    # keep only finance-related posts
    df = df[df["text"].apply(has_financial_keyword)]

    df = df.reset_index(drop=True)
    os.makedirs(data_dir, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Clean posts: {len(df)}")
    print(f"Cleaned data saved to: {output_path}")


if __name__ == "__main__":
    clean_stream()
