# Three-to-five-minute demonstration

Prepare the synthetic index with the [installation guide](installation.md), launch Streamlit, and start with **Reset workspace** if necessary. The walkthrough uses only the included synthetic resumes.

| Time | Action | Suggested narration |
| --- | --- | --- |
| 0:00 | On **Overview**, select **Use Python backend example**. On **Search**, select **Search synthetic resumes**. | “This searches a local synthetic corpus. The encoder retrieves passages and the application interprets the requirements.” |
| 0:35 | Open **Shortlist** and switch between **Supported evidence** and **Evidence review**. | “The evaluated pool and the returned list have different counts. A review result may have relevant evidence and still need verification of a mandatory criterion.” |
| 1:10 | Select **Inspect evidence**. Open a mandatory criterion, then **Technical source details** on a cited passage. | “The overall alignment score combines component scores using effective weights. Contributions are points in the total. A source label and exact location make the assessment inspectable.” |
| 1:55 | Open **Compare**, select two distinct candidates, and read **Why this order**. | “Evidence groups take precedence. Within a group, the ordering uses the underlying scores. The exact diagnostics remain available.” |
| 2:30 | Open **Interviews**, choose a candidate, enter `Python` in **Focus topics**, and select **Generate questions**. | “Questions are grounded in the current assessment, and hypothetical follow-ups are labeled. This and comparison reuse the current shortlist.” |
| 3:00 | In **Assistant**, submit `Experience with Python and AWS, 3 years preferred.` Then enter `Change to 36 months of overall experience.` | “The ambiguous proposal stays pending while the last successful results remain active. The explicit scope clears clarification and preserves the optional priority.” |
| 3:40 | Open **Evaluation** to show the benchmark and live-session sections. | “These are archived synthetic experiments. Combined historical recall and supported-group recall answer different questions. A human reviewer makes hiring decisions.” |

The verified example returned both evidence groups. Exact displayed ranks can change with the query, so demonstrate the evidence and ordering rules rather than a particular candidate position.

## Application views

![Shortlist with separate supported-evidence and evidence-review groups](images/shortlist.png)

![Source-linked criterion with an expanded excerpt and chunk location](images/candidate-evidence.png)

![Side-by-side candidate comparison with its ranking rationale](images/comparison.png)

See the [workspace guide](application-guide.md) and [evaluation methodology](evaluation-methodology.md).
