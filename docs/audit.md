# What two audits found

After the new version worked, all of it was checked again, twice. The first audit read every line and
tried about 200 real PDFs. The second one attacked the app: damaged files, random text, papers from
other fields, a real language model, a screen reader check and three browsers.

These are the problems that mattered, and all of them are fixed.

## Wrong or missing text

| Problem | How it showed |
| --- | --- |
| Everything after "References" was treated as references, so appendices were missing | One paper lost 63% of its text |
| Letter pairs vanished | "different" became "di erent" |
| Formula letters vanished | "for every ≥ 2" instead of "for every T ≥ 2", in 20 of 198 papers |
| Accents stood beside their letter | "M¨uller" was not found by "Müller", in 98 of 198 papers |
| The page number stuck to the last word of a page | In 17 of 198 papers |
| A hyphen vanished when a line ended inside a longer compound | "stateof-the-art", in 58 of 179 papers |
| Footnotes cut sentences in half when they continued in the next column | Quotes with half a footnote in the middle |
| Sentences that run onto the next page were shown cut off | 213 page breaks in 36 papers |
| An "Abstract" label could last for 30 pages | Wrong section under a quote |

## Wrong answers

| Problem | How it showed |
| --- | --- |
| The quote check ignored the decimal point | 15 passed for 1.5 |
| The quote check stopped at the end of a page | A real quote was marked "Not verified" |
| A shortened quote ("The model ... has two layers") failed if its first words also came earlier | The same, found with random text |
| "What are the limitations?" found the limits of hardware and of other papers | Seen in papers from other fields |
| "What does this paper propose?" failed when the abstract had no heading | The same |
| Rows of tables used up room in the results | Small loss on real PDFs |

## Crashes and dead ends

| Problem | How it showed |
| --- | --- |
| Turning to a damaged page stopped the app | Found with random damage |
| Some damaged Word files stopped the app | The same |
| A failed AI request was sent again on every click | It could use up a paid key |
| The hosted page could say "Starting Python" forever | When a download failed |

## Harder to use than necessary

| Problem | How it showed |
| --- | --- |
| The picture of the page had no description for screen readers | Found with axe, an accessibility checker |
| Links and small text were too pale, and heading levels were skipped | The same |

One warning is left: the upload box, which is part of Streamlit, has a small labelling mistake.

## A mistake in the evaluation

The first error margins were too narrow. They treated questions about the same paper as independent.
They are not, so the margins are now computed from whole papers.

## Did it help?

On average, a little. Most fixes matter a lot for the papers they affect and not at all for the
others. The README has the scores.
