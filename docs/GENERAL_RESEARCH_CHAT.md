# General Materials Chat Capability

Mat-AI can answer foundational materials-science questions from the local
literature index, including:

- catalyst categories and material systems;
- common rational catalyst-design methods;
- battery chemistries, component materials and mature versus research routes;
- definitions, mechanisms and comparisons covered by the local corpus.

The broad-topic map is stored in:

```text
data/literature/materials-domain-overviews.md
```

It is indexed in both BM25 and the Qwen3 dense index. It is explicitly labelled
as a static foundation overview, not a current literature ranking.

## Researcher and research-group questions

Person, team and organization overview questions are not sent to the static
local literature index, because semantic neighbours in a materials corpus can
be wrongly attributed to a person.

The runtime first checks a small curated materials-entity prior table:

```text
data/literature/materials-entity-priors.json
```

The match is exact-on-normalized-alias and uses the longest alias; it does not
guess an identity from semantic similarity.  A hit answers in this order:

1. the most likely materials-science organization and research group;
2. stable research directions;
3. a caveat that another institution may have a same-name researcher.

The source is marked as a built-in curated prior, not as a local paper search
or online database verification.  If no prior matches, the question goes to
Qwen3-14B with an instruction to give a reasonable materials-domain candidate
first when one exists, and to say information is insufficient when none exists.

## Freshness boundary

Interactive Chat does not automatically call the optional online literature
tool, so it cannot prove that a method or a research group's output is
“latest”, “recent” or “state of the art” on the current date.  The explicit
tool-lab path `search_online_literature` can return date-bearing results, but
that behavior must be reported separately.

When a question contains freshness terms:

1. the retrieval query removes the unsupported freshness modifier;
2. local static evidence is retrieved normally;
3. the final-answer prompt forbids calling the evidence “latest”;
4. the result contains:

```json
{
  "freshness": {
    "requested": true,
    "verified": false,
    "reason": "local_static_corpus_only",
    "online_search_available": false
  }
}
```

A verified freshness answer requires an online tool with date-filtered search
over Crossref, OpenAlex, Web of Science, Scopus, arXiv or publisher APIs.  For
built-in entity priors, a freshness question such as “刘建军课题组最近最新
研究方向” still returns the stable overview but adds a `[时效边界]` note and
sets `freshness.verified=false`; it must never present the static overview as a
recent-publication conclusion.

## Verified output shapes

For a broad catalyst question, the answer should distinguish heterogeneous,
homogeneous, electrocatalytic and photocatalytic systems instead of reducing
the field to single-atom catalysts.

For a battery question, the answer should separate battery chemistries from
component materials and include cathodes, anodes, electrolytes and interfaces.

These behaviors are covered by the local overview document and validated in
runtime regression checks.
