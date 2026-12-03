# Privacy and compliance note

Status: 2026-12-03, written for release 1.0. It covers NFR-PRIV-04, NFR-PRIV-05, NFR-COMP-01 to NFR-COMP-03 and the open questions Q-06, Q-08 and Q-09. Items marked **Open** must be settled before Aletheia is offered to the public.

## 1. What Aletheia stores (NFR-PRIV-05)

| Data | Why | Kept for |
|---|---|---|
| Questions and answers (conversations) | Show the history and continue a conversation | 30 days, then deleted by the retention job |
| Feedback (thumbs, reasons, free text) | Improve answer quality | 90 days; the free text is removed after 30 days |
| Rate-limit and daily spend counters | Abuse protection and the spend cap | Rolling windows (minutes to one day) |
| Session cookie (random ID) | Keep one user's conversations apart without an account | Session |
| Admin login cookie (admins only) | Keep an admin signed in | 8 hours |
| Language choice (browser local storage, not a cookie) | Remember English or German | Until changed |

- There are no accounts for users, no analytics and no tracking cookies. The session cookie and the stored language choice are strictly necessary for the service the user asks for, and the admin cookie is used only by admins, so no consent banner is used. *Confirm this reading of the ePrivacy rules before going public.*
- Users are told not to put personal data into questions (privacy page, section 6).

## 2. Language model provider (NFR-PRIV-04, Q-08)

| Setting | Provider | Where | Training on prompts |
|---|---|---|---|
| Development | Ollama, Qwen2.5-7B, on the developer's machine | Local | None: nothing leaves the machine |
| Deployed | Mistral AI, La Plateforme API | EU | Must be **off**, see below |
| Evaluation judge | Mistral Small (D-37) | EU | Test questions only; no user data |

**Open (Q-08):** published summaries of Mistral's terms say that paid API plans are opted out of training by default, while the free tier is opted **in** by default and must be switched off in the Admin Console under Privacy. The opt-out does not apply to data sent before it is set. API logs are kept for 30 days for abuse monitoring. Before going live:
1. Check which plan the production key is on.
2. Make sure the training opt-out is set.
3. Record the plan and the date here.

Never send real user traffic on a key that is opted in.

## 3. Tracing (NFR-PRIV-02, Q-09)

Langfuse Cloud, EU region (Ireland). **Answer to Q-09: no, not on the free plan.** The Hobby plan only limits how far back data can be *viewed* (30 days); it does not delete it. Configurable retention needs the Pro plan, which is over the budget (D-06).

**Decided (D-38, 2026-12-03): option a, metadata only.** The options were:
- **a. Metadata only (recommended):** traces keep timings, token counts, cost, config and record IDs, but not the question or answer text. This meets NFR-PRIV-02 at no cost; debugging uses the 30-day conversation store instead.
- b. Self-host Langfuse in the Compose stack, with a retention job.
- c. Pay for Langfuse Pro.

## 4. EU AI Act classification (NFR-COMP-01)

- **What Aletheia does:** it answers questions about public vehicle recall and complaint records and cites the records it used.
- **Not high-risk:** it makes no decisions about people, scores nobody, and is not used in any Annex III area (employment, credit, education, essential services, law enforcement and so on). It is not a safety component of a vehicle. So it falls outside the high-risk categories.
- **Not a prohibited practice** under Article 5.
- **Transparency duties apply (Article 50).** They have applied since 2 August 2026; the Digital Omnibus delayed the high-risk rules, not these.
  - **50(1), users interact with an AI system:** met. The chat says answers are AI-generated (FR-UI-11), and the privacy page repeats it.
  - **50(2), machine-readable marking of AI-generated output:** **Open.** Check before going public whether, and how, it applies to short cited text answers. The grace period for systems already on the market ended on 2 December 2026, and Aletheia is not on the market yet, so it would apply from launch.
- A company that deploys Aletheia should review this note for its own use case.

## 5. Data source terms (NFR-COMP-03, Q-06)

- The recall and complaint flat files come from NHTSA's Office of Defects Investigation. Data.gov lists them as **US public domain** (`us-pd`).
- **Answer to Q-06: no specific attribution wording is required.** Aletheia still credits the source in the UI ("Source: NHTSA") and on every record view (FR-UI-11, FR-ING-11).
- NHTSA does not endorse Aletheia; the data can contain errors that Aletheia does not correct (privacy page).

## 6. Privacy page text (for the frontend)

Add these points to the existing four paragraphs (`privacy.body1` to `body4`):

- **EN:** "Please do not include personal data, such as names, addresses or phone numbers, in your questions." · "We use one strictly necessary cookie, a random session ID, and your browser remembers your language choice. There are no analytics or tracking cookies." · "When Aletheia runs online, answers are generated by Mistral AI in the EU, under terms that do not allow training on your questions."
- **DE:** "Bitte geben Sie in Ihren Fragen keine personenbezogenen Daten an, etwa Namen, Adressen oder Telefonnummern." · "Wir verwenden ein technisch notwendiges Cookie mit einer zufälligen Sitzungs-ID, und Ihr Browser speichert Ihre Sprachwahl. Es gibt keine Analyse- oder Tracking-Cookies." · "Im Online-Betrieb erzeugt Mistral AI in der EU die Antworten, zu Bedingungen, die kein Training mit Ihren Fragen erlauben."
