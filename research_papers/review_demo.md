# Claim-Level Evidence Verification in Medical AI: A Critical Review of Retrieval, Structured Representation, and Agent Workflows

Demonstration draft for scope and writing-style review. This is a preliminary narrative synthesis of three supplied papers, not a completed systematic review. No original clinical experiments or VeriMed-X performance results are reported.

## Proposed scope and protocol

**Review question:** How do retrieval, structured evidence representation, and claim-level verification address unsupported statements in medical language-model outputs, and what evidence supports their reliability?

**Planned coverage:** January 2021 to September 9, 2026, with earlier foundational studies included where necessary. Separate biomedical literature question answering from patient-record synthesis; their evidence sources, tasks, and risks differ.

**Search plan:** Search PubMed, IEEE Xplore, and ACL Anthology; use Google Scholar for citation tracing. Search arXiv and medRxiv separately for emerging work. Adapt and record the following conceptual query for each database:

`("large language model" OR LLM OR "generative AI") AND (medical OR biomedical OR clinical) AND ("retrieval augmented generation" OR "claim verification" OR "natural language inference" OR "multi-agent" OR hallucination OR "factual consistency")`

**Include:** Primary studies with explicit tasks, described evidence sources, and empirical evaluation of retrieval grounding, claim verification, or structured representation. Include general-domain methods only when they directly inform the taxonomy. Record peer-reviewed publications and preprints separately, linking multiple versions of the same study.

**Exclude:** Promotional descriptions without evaluable methods; duplicates; unrelated imaging-only systems; and reports without enough methodological detail to interpret their results. Retain material reporting inconsistencies in a quality-assessment log rather than silently correcting them.

**Extract:** Publication status, task, dataset provenance, model/version, retrieval corpus, claim unit, verifier, reference-label construction, human adjudication, baselines, uncertainty estimates, error severity, omissions, abstention, runtime, and reproducibility resources. Assess clinical applicability separately from benchmark performance.

**Status:** The three supplied PDFs were inspected, with targeted examination of methods and results. Publication records were checked online. A comprehensive database search, duplicate removal, and independent screening have not been conducted. Screening counts and pooled effects must not be invented.

## Proposed manuscript outline

1. Introduction and review questions.
2. Literature-search methods and quality assessment.
3. Taxonomy: retrieval grounding; structured representation; atomic-claim verification; agent orchestration; evaluation and oversight.
4. Comparative synthesis by task and evidence type.
5. Failure modes: retrieval mismatch, unsupported synthesis, lost qualifiers, contradictory evidence, and omissions.
6. Research gaps and evaluation priorities.
7. Illustrative architecture: implications for VeriMed-X.
8. Limitations and conclusions.

## Sample abstract

Medical language-model systems require evaluation methods that connect individual statements to supporting evidence. This preliminary narrative review examines three complementary approaches: atomic-fact evaluation, biomedical claim verification, and structured patient-data representation. The supplied studies are organized by the stage at which they intervene and the evidence used to evaluate their outputs. Their findings cannot be combined into a single estimate of effectiveness because they address different tasks and use different outcome definitions. The initial appraisal also identifies an internal numerical inconsistency in one clinical preprint, limiting interpretation of its claimed improvement. The resulting framework distinguishes evidence support, answer completeness, and clinical applicability, and motivates a broader review of how retrieval and agent workflows should be evaluated before claims of clinical reliability are made.

## Sample introduction and critical synthesis

Evaluating a generated answer as a single unit can conceal differences in the support available for its constituent statements. FActScore addresses this problem by decomposing long-form outputs into atomic facts and estimating the proportion supported by a designated knowledge source [1]. This provides a methodological foundation for finer-grained assessment, but its biographical evaluation setting does not establish performance on medical tasks.

Biomedical verification introduces additional distinctions. MedRAGChecker combines evidence-grounded natural language inference with knowledge-graph consistency signals to assess individual claims [2]. Its diagnostic approach motivates separating unsupported statements from contradictions instead of collapsing both into a single answer-level judgment. For this review, the central comparison is therefore between the kinds of error that each method can identify, rather than between headline scores calculated under different conditions.

Representation quality warrants a separate category. Scanlin and colleagues compare raw-text and structured-artifact conditions using synthetic patient vignettes [3]. However, the supplied manuscript reports unsupported-claim rates of 5.0% for baseline generation and 8.4% for artifact-based single-pass generation while describing the latter as a 40% relative reduction from baseline. Those figures do not support that interpretation. The discrepancy requires clarification before the claimed reduction can be used as evidence of effectiveness. Moreover, results from this synthetic setting cannot establish that retrieval generally increases hallucination across clinical applications.

Taken together, these studies motivate a review framework that separates representation, generation, and verification. Our proposed synthesis would additionally assess whether a system omits necessary information, preserves the conditions attached to a claim, and communicates unresolved evidence appropriately. These are evaluation priorities proposed by this review, not demonstrated capabilities of VeriMed-X.

## Preliminary evidence map

| Source | Evidence setting | Taxonomy role | Limitation for synthesis |
| --- | --- | --- | --- |
| FActScore [1]; supplied paper3.pdf; EMNLP 2023 | Long-form biographies evaluated against a knowledge source | Atomic factual precision | Transfer to medical claims requires validation; precision alone does not establish completeness |
| MedRAGChecker [2]; supplied paper2.pdf; arXiv v1, 2026 | Biomedical question answering | NLI and knowledge-graph claim verification | Treat supplied version as a preprint; benchmark findings do not establish patient outcomes |
| Representation Before Retrieval [3]; supplied paper1.pdf; medRxiv v1, 2026 | Synthetic patient vignettes | Structured representation and agent workflow | Internal numerical inconsistency; synthetic evaluation; unreviewed supplied version |

## Proposed research gaps to investigate

These are provisional questions from the seed papers, not claims that the entire literature has neglected them:

- Does claim decomposition preserve negation, temporal scope, population restrictions, and uncertainty?
- Can evaluation distinguish evidence that was not retrieved from claims contradicted by the available evidence?
- Does verification improve completeness and clinically consequential error detection as well as factual precision?
- Do added agents improve results when retrieval, model access, and computational budgets are held comparable?
- How do systems handle conflicting studies, updated guidance, and stale cached evidence?
- How well do automated verification labels agree with independent clinical adjudication?

## Figure plan

The inspected team diagram, `UML_daigrams/WhatsApp Image 2026-09-09 at 11.03.27.jpeg`, depicts a VeriMed-X application pipeline with retrieval, synthesis, claim extraction, verification, and storage. It can support an illustrative architecture section after labels and source attribution are confirmed. It is not an empirical result or a literature-selection flowchart.

For the main review, use an original conceptual figure:

```mermaid
flowchart LR
    A[Question and context] --> B[Retrieve relevant evidence]
    B --> C[Generate answer]
    C --> D[Extract claims and preserve qualifiers]
    B --> E[Assess claim support]
    D --> E
    E --> F[Supported / contradicted / insufficient evidence]
    F --> G[Revise, abstain, or request human review]
```

Caption: Proposed conceptual organization of evidence verification, synthesized for this review. Arrows indicate information flow, not demonstrated effectiveness.

## Editorial assessment of this demo

**Recommendation: Major revision before submission.**

- **Originality:** A useful organizing distinction is present, but novelty requires comparison with existing reviews.
- **Methodology:** Expand beyond the seed papers and document actual searches, eligibility decisions, and appraisal.
- **Results:** Resolve or explicitly qualify source inconsistencies; do not pool incomparable outcomes or invent project metrics.
- **Writing:** Maintain consistent terminology and citation mapping. Final references should be formatted for the selected venue.

## References

[1] S. Min, K. Krishna, X. Lyu, M. Lewis, W.-t. Yih, P. W. Koh, M. Iyyer, L. Zettlemoyer, and H. Hajishirzi. “FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.” EMNLP, 2023, pp. 12076–12100. https://aclanthology.org/2023.emnlp-main.741/

[2] Y. Ji, M. G. Kwak, H. Zhang, X. Wu, C. Li, and Y. Wang. “MedRAGChecker: Claim-Level Verification for Biomedical Retrieval-Augmented Generation.” arXiv:2601.06519, supplied version v1, 2026. https://arxiv.org/abs/2601.06519v1

[3] J. Scanlin, A. Cuesta, and M. Varsavsky. “Representation Before Retrieval: Structured Patient Artifacts Reduce Hallucination in Clinical AI Systems.” medRxiv, February 16, 2026. Preprint. https://www.medrxiv.org/content/10.64898/2026.02.13.26346256v1

## Skill status

The installed find-skills and PDF skills were used. Search located academic-paper-reviewer candidates, including a listing matching the supplied description. The five requested third-party skills have not been installed or represented as active. Their requested review, citation, and writing criteria inform this demonstration directly from the user's brief. Exact packages and source instructions still need verification before installation. Gravitational-wave reporting conventions are outside the scope of this medical review.
