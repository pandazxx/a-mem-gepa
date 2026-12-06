# How we train the memory prompts, explained for everyone

This is the non-technical walkthrough of the training process as it works
today: one prompt at a time, in four stages, with a check between stages.
No code, no maths beyond counting. If you want the engineering detail
behind any step, [02-training-explained.md](02-training-explained.md) has
it, and the decision records in [decisions/](decisions/README.md) have the
reasons. Where a diagram has colours, **yellow** means "this is what we are
changing" and **grey** means "this stays exactly as it is".

## 1. The one-minute version

A chatbot that talks to someone for months needs a memory. A-MEM is one
such memory: it writes a small index card for every message, files each
card next to related ones, and sometimes updates older cards when new
information arrives. Later, when asked a question about the conversation,
it pulls the most relevant cards and answers from them.

Every filing decision is made by an AI model following a written
instruction sheet. The people who built A-MEM wrote four such instruction
sheets by hand. Our question is: **if we let a second AI rewrite those
instruction sheets, judging only by how well the questions get answered
afterwards, do the answers get better?**

We rewrite one instruction sheet at a time, test each result on
conversations the rewriting process never saw, and only keep a rewrite
that survives that test.

```mermaid
flowchart LR
    A["Paper's 4 instruction sheets"] --> B["Rewrite sheet 1<br/>(note writing)"]
    B --> C{"Better on unseen<br/>conversations?"}
    C -->|yes| D["Keep it, rewrite sheet 2"]
    C -->|no| E["Discard it, rewrite sheet 2<br/>from the original"]
    D --> F["... sheet 3, sheet 4"]
    E --> F
    style A fill:#e8eef7,stroke:#5a6b85
    style B fill:#ffe9a8,stroke:#b8860b,stroke-width:3px
    style D fill:#ffe9a8,stroke:#b8860b,stroke-width:3px
    style E fill:#ffe9a8,stroke:#b8860b,stroke-width:3px
    style F fill:#ffe9a8,stroke:#b8860b,stroke-width:3px
```

## 2. The librarian and the four instruction sheets

Think of the memory as a librarian who receives one message at a time
from a long conversation and keeps a card catalogue.

```mermaid
flowchart TD
    M["A message arrives<br/>'Alice: I adopted a dog named Rex'"]
    M --> S1["Sheet 1: WRITE THE CARD<br/>The librarian writes keywords, a one-line summary and tags"]
    S1 --> F["File it, and look up the 5 most similar cards already in the drawer"]
    F --> S2["Sheet 2: DECIDE<br/>Does this new card change anything about those 5?<br/>Nothing / link them / rewrite them / both"]
    S2 -->|nothing| N["Next message"]
    S2 -->|link| S3["Sheet 3: LINK<br/>Which of the 5 should be cross-referenced to the new card?"]
    S2 -->|rewrite| S4["Sheet 4: REWRITE<br/>Update the summaries and tags of the affected old cards"]
    S3 --> N
    S4 --> N
    classDef sheet fill:#ffe9a8,stroke:#b8860b,stroke-width:3px
    classDef fixed fill:#e8eef7,stroke:#5a6b85
    class S1,S2,S3,S4 sheet
    class F fixed
```

The four yellow boxes are the four instruction sheets. In the code they
are called `note_construction`, `evolution_decision`,
`evolution_strengthen` and `evolution_update_neighbors`; in this document
they are "write the card", "decide", "link" and "rewrite".

Why they matter for answering questions later:

- **Write the card** decides what the card *says* about the message. The
  message itself is always kept word for word, so no facts are lost. But
  when a question comes in, the search looks at the keywords and summary,
  not at the raw message. A card about Rex that never mentions "beach"
  will not be found by a question about the beach.
- **Decide** controls how much filing work happens at all. Too little and
  cards never get connected. Too much and everything is connected to
  everything, which is as useless as nothing.
- **Link** decides which cards get cross-referenced. When a card is pulled
  for a question, the cards it links to come along with it.
- **Rewrite** decides how old cards are updated. This is the risky one: a
  careless rewrite can erase the one word a later question needed.

Everything else, the search itself and the part that reads the retrieved
cards and writes the answer, is fixed. It uses the paper's own
instructions and is never changed. That is deliberate: if the answering
step could also change, we would not know whether a better score came
from better memory or from better answer wording.

## 3. What "training a prompt" means here

An instruction sheet is just text. Training it means: run the whole
librarian process with the current sheet, see where it went wrong, rewrite
the sheet, and check whether the rewrite did better. No model weights are
touched. The only thing that changes is the wording of one sheet.

The rewriting is done by a second AI model, which we will call the
**coach**. The coach never sees inside the librarian's head. It sees the
game tape: which message came in, what card the librarian wrote for it,
and which question later failed because that card was never found.

```mermaid
flowchart LR
    Q["Question later asked:<br/>'Where does Rex like to go?'<br/>Correct: the beach. Answered: the park."]
    Q --> E["We know which message held the answer:<br/>'Rex loves the beach in June'"]
    E --> C{"Was that message's card<br/>among the ones pulled up?"}
    C -->|no| B["Librarian's fault.<br/>Show the coach the card that was written<br/>for that message, and the question it later sank."]
    C -->|yes| A["Probably the answer-writer's fault.<br/>Not the librarian's problem; left out of the coach's notes."]
    classDef sheet fill:#ffe9a8,stroke:#b8860b,stroke-width:3px
    class B sheet
```

The dataset we use, LoCoMo, tells us for every question exactly which
message contains the answer. That is what lets us assign blame fairly: a
wrong answer only counts against the librarian if the right card was not
pulled up.

## 4. Why one sheet at a time

The first full training run let the coach rotate: rewrite sheet 1 this
round, sheet 2 next round, sheet 3, sheet 4, back to sheet 1. After six
days of computing, the winning set of sheets was different from the
original in all four places. It scored better on the conversations used
during training and *worse* on the conversations held back for the final
check. And there was no way to tell which of the four rewrites had helped
and which had hurt.

Compare it to tuning a radio with four knobs by turning all four a little
at random each time. Even if the sound gets better, you do not know which
knob did it, and you certainly cannot write down "knob 3 should be at 7".

So now we hold three knobs still and turn one.

```mermaid
flowchart LR
    subgraph Before["Before: all four sheets change during one run"]
        direction LR
        b1["write ✎"] --- b2["decide ✎"] --- b3["link ✎"] --- b4["rewrite ✎"]
    end
    subgraph Now["Now: one run changes one sheet"]
        direction LR
        n1["write ✎"] --- n2["decide 🔒"] --- n3["link 🔒"] --- n4["rewrite 🔒"]
    end
    Before -.->|"result could not be attributed"| Now
    classDef sheet fill:#ffe9a8,stroke:#b8860b,stroke-width:3px
    classDef fixed fill:#e8eef7,stroke:#5a6b85
    class b1,b2,b3,b4,n1 sheet
    class n2,n3,n4 fixed
```

Two things make "frozen" more than a promise:

1. The training tool is told to only ever hand the coach sheet 1. When it
   builds a new candidate it copies the old one and swaps in only the
   sheets the coach was asked about, so the other three cannot drift.
2. Separately, before any candidate is run, its three frozen sheets are
   compared letter by letter with the starting versions. A candidate that
   differs is given a score of zero without running, exactly as if it had
   been written in the wrong format.

What we give up: a pair of changes that only helps *together* (say, a new
way of writing cards that only pays off with a new way of linking them)
will not be found. We accept that. Right now, one clearly attributed
improvement is worth more than a possibly larger one nobody can explain.

## 5. The four stages and their order

```mermaid
flowchart TD
    P["Paper's original 4 sheets"]
    P --> S1["Stage 1<br/>Rewrite WRITE THE CARD<br/>decide, link, rewrite frozen"]
    S1 --> G1{"Honesty check<br/>(section 7)"}
    G1 -->|passes| S2["Stage 2<br/>Rewrite DECIDE<br/>starts from stage 1's winner"]
    G1 -->|fails| S2x["Stage 2<br/>Rewrite DECIDE<br/>starts from the original sheets"]
    S2 --> G2{"Honesty check"}
    S2x --> G2
    G2 --> S3["Stage 3<br/>Rewrite LINK"]
    S3 --> G3{"Honesty check"}
    G3 --> S4["Stage 4<br/>Rewrite REWRITE"]
    S4 --> G4{"Honesty check"}
    G4 --> R["Final set: the paper's sheets with every rewrite that survived its check"]
    classDef sheet fill:#ffe9a8,stroke:#b8860b,stroke-width:3px
    classDef fixed fill:#e8eef7,stroke:#5a6b85
    class S1,S2,S2x,S3,S4 sheet
    class P fixed
```

Why "write the card" goes first: it is upstream of everything else. Its
keywords and summary are what the search reads, *and* what the other
three sheets receive as their input. Fixing it first means the later
stages are tuned against the cards they will actually see. It is also the
step that runs on every single message, so a stage spent on it has the
most evidence to learn from. The other three follow the order in which
the librarian uses them: decide, then link, then rewrite.

Every stage is a fresh run. It starts from the previous stage's winner
(or from the original sheets, if that winner failed its check), keeps its
own records, and can be paused and resumed on its own.

## 6. Inside one stage

A stage is a loop, repeated until a fixed budget of effort is spent.

```mermaid
flowchart TD
    START["Starting sheet (the stage's seed)"]
    START --> V0["Score it on the 2 practice conversations<br/>(about 140 questions)"]
    V0 --> PICK
    subgraph LOOP["One round, repeated until the budget runs out"]
        PICK["Pick a promising candidate so far"]
        PICK --> PLAY["Run the librarian on 2 training conversations<br/>with that candidate's sheets, answer ~15 questions each"]
        PLAY --> TAPE["Assemble the game tape for THE ONE sheet being trained<br/>(section 3)"]
        TAPE --> COACH["Coach reads the tape and rewrites that one sheet"]
        COACH --> SAME["Run the rewritten sheet on the SAME 2 conversations"]
        SAME --> WIN{"Did it beat<br/>its parent?"}
        WIN -->|no| PICK
        WIN -->|yes| FULL["Score it on the 2 practice conversations<br/>and add it to the pool"]
        FULL --> PICK
    end
    PICK -->|budget spent| OUT["Stage winner: the candidate with the best practice score"]
    classDef sheet fill:#ffe9a8,stroke:#b8860b,stroke-width:3px
    class COACH sheet
```

Three ideas in that loop are worth knowing by name, because they come up
in the experiment write-ups:

- **Reflection.** The coach does not change words at random. It reads
  real failures and reasons about why they happened before rewriting.
- **Cheap check before expensive check.** A rewrite is first compared
  with its parent on the two conversations just played. Only a rewrite
  that wins that cheap comparison earns the costly scoring on the
  practice conversations.
- **The pool, not a single leader.** The tool keeps every candidate that
  is the best at *something*, for example the best on date questions
  even if mediocre overall, and may pick any of them as the next parent.
  This stops rare question types from being averaged away. The technical
  name is the Pareto front.

**What the coach is actually told.** The coach receives one message,
built from a fixed template that ships with the GEPA library. In plain
words it says: "Here is the instruction sheet the librarian was given.
Here are some examples of what the librarian was asked, what it produced,
and feedback on how that could have been better. Write a new instruction
sheet; keep any task-specific facts and any strategy that worked." The
examples are the game tape from section 3, at most five per round, each
with three parts: the input (the message, and the question later asked
about it), the librarian's output (the card it wrote), and the feedback
(which question failed, what was answered, what was correct, and whether
the card was even pulled up). Every example ends with a reminder of the
two hard rules: keep the fill-in-the-blank slots exactly as they are,
and keep the answer format the fixed parser can read. The coach's reply
is the new sheet, nothing else. The template is quoted verbatim in
[02-training-explained.md](02-training-explained.md), section 6.3.

The ten conversations in the dataset are split once and for all:

| conversations | used for | who sees them |
|---|---|---|
| 5 | training: the game tape the coach learns from | the coach, every stage |
| 2 | practice scoring: picking the stage winner | the training tool, every stage |
| 3 | the honesty check (section 7) | nobody until a stage is finished |

The split is by conversation, not by question, because a memory is built
from a whole conversation before any question is asked. Mixing questions
from the same conversation across the groups would leak answers.

## 7. The honesty check between stages

A rewrite that scores well on the two practice conversations may simply
have learned those two conversations' quirks. That is exactly what
happened in the first run. So each stage ends with an exam on the three
conversations that were locked away.

```mermaid
flowchart LR
    W["Stage winner"] --> E["Build memory for the 3 locked-away conversations<br/>with the winner's sheets AND with the original sheets"]
    E --> Q["Answer every question of those conversations, both ways<br/>(about 600 questions each)"]
    Q --> D["For every question: winner's score minus original's score"]
    D --> CI["Average the differences, with a range of uncertainty"]
    CI --> J{"Is the range clearly<br/>above zero?"}
    J -->|yes| K["Keep: it seeds the next stage"]
    J -->|no / unclear| X["Do not keep: next stage seeds from the previous accepted sheets"]
```

Two details that matter when reading the numbers:

- The comparison is **paired**: both versions answer the identical
  questions, and we look at the difference per question. Six hundred
  paired differences say much more about a small gain than two separate
  averages would.
- The result comes with a **range**, not just a number. "Plus 0.6 points,
  range minus 2.4 to plus 3.5" means the honest summary is "we cannot
  tell". A keep requires the whole range to sit above zero. With only
  three exam conversations, that bar is deliberately hard to clear.

Deciding whether to keep a winner is done by a person after reading that
table, not by the tool. The reasoning and the table go into a short
write-up under [experiments/](experiments/README.md), one per stage.

## 8. What a stage costs

Everything in this project runs on a local 9-billion-parameter model on
the user's own machine, so the cost is time, not money. The expensive
unit is **building a memory**: replaying one whole conversation through
the librarian, hundreds of messages, each needing one to four model calls.

| unit of work | measured in the first run |
|---|---|
| build the memory for one conversation | about an hour and a half |
| answer one question against a built memory | about six seconds |
| one training round (2 builds + a few dozen questions) | about three hours |
| scoring a candidate on the practice conversations | about three hours (2 builds) |

A stage is given a budget expressed in "scored questions". The default
works out to roughly: the starting sheet scored once, four to five
rewrites good enough to earn a full practice scoring, and a few dozen
coaching rounds in between. Expect a stage to run for several days. Four
stages add up to somewhat more than the first all-at-once run did, in
exchange for four results that can each be explained.

Things that keep it from being worse:

- Every built memory is saved on disk, labelled by the exact sheets that
  built it. Scoring the same candidate again, or resuming after an
  interruption, costs nothing. Stage 1 starts from the original sheets,
  whose practice memories already exist from the first run.
- A build in progress saves its state every 20 messages, so an
  interruption loses at most 20 messages of work.
- Progress lines with time estimates are printed throughout, so a run
  can be checked on without being disturbed.

```mermaid
flowchart LR
    subgraph Stage["Where a stage's time goes"]
        B["Building memories<br/>about 96%"]
        Qa["Answering questions<br/>about 3%"]
        Co["Coaching<br/>under 1%"]
    end
    style B fill:#ffe9a8,stroke:#b8860b
    style Qa fill:#e8eef7,stroke:#5a6b85
    style Co fill:#e8eef7,stroke:#5a6b85
```

## 9. Why a stage can take days, and why the shortcut only helps sheet 1

Two things changed recently and it is easy to blame the wrong one. One
change made answering deterministic. The other was running a sheet-2 stage
with bigger coaching rounds and a stricter gate. The first costs nothing.
The second is where the days went.

### 9.1 What the deterministic-answering change touches

Every rollout has two halves. Building the memory uses sheets 1 to 4 and is
untouched by the change: it still runs at the paper's settings, and the
memories it produces are the same ones the final honesty check reuses.
Answering questions is the only half that changed: it now runs with the
model's randomness turned off, so the same memory asked the same question
gives the same answer every time. Turning randomness off does not make a
call slower. It makes the score stop wobbling.

```mermaid
flowchart LR
    subgraph Build["Build the memory  (unchanged, ~1 hour per conversation)"]
        S1["Sheet 1 write"] --> S2["Sheet 2 decide"] --> S3["Sheet 3 link"] --> S4["Sheet 4 rewrite"]
    end
    subgraph Answer["Answer the questions  (now deterministic, ~5 seconds each)"]
        Q["Question"] --> K["Make search words"] --> R["Pull cards"] --> A["Write answer"]
    end
    Build --> Answer
    classDef sheet fill:#ffe9a8,stroke:#b8860b,stroke-width:3px
    classDef det fill:#e6f4ea,stroke:#2e7d32,stroke-width:2px
    class S1,S2,S3,S4 sheet
    class K,A det
```

### 9.2 The shortcut, and the one sheet it works for

The "rewrite only the cards a question needs" shortcut from the proxy work
is real, and it made the sheet-1 rerun take 3.6 hours instead of 26. But
look at what it relies on. Sheet 1 writes one card from one message,
independently of every other card. So for a new sheet-1 candidate we can
load the drawer that the old sheets built, pull out just the cards the
questions depend on, rewrite those with the new sheet, and put them back.
Nothing else in the drawer is affected.

```mermaid
flowchart LR
    D["Drawer built once<br/>with the old sheets"] --> P["Pick the few cards<br/>the questions depend on"]
    P --> W["Rewrite only those<br/>with the new sheet 1"]
    W --> Q["Answer the questions"]
    classDef cheap fill:#e6f4ea,stroke:#2e7d32,stroke-width:2px
    class P,W cheap
```

Sheets 2, 3 and 4 are different in kind. They do not describe one card;
they describe how a card *relates to the five cards that were already in
the drawer when it arrived*. Which five those were depends on every card
filed before it. What sheet 3 linked, and what sheet 4 rewrote, then
changes what the next message's five neighbours look like. It is a chain,
and the chain has to be replayed from the first message to know where it
ends. There is no "just redo the cards for this question", because the
cards for this question were shaped by cards that have nothing to do with
it.

```mermaid
flowchart LR
    M1["msg 1"] --> M2["msg 2"] --> M3["msg 3"] --> Mn["... msg 300"]
    M2 -. "its 5 neighbours came<br/>from what msg 1 filed" .-> M1
    M3 -. "its neighbours and links depend<br/>on what sheets 2-4 did at msg 2" .-> M2
    Mn -. "and so on, all the way back" .-> M3
    classDef chain fill:#f6e0e0,stroke:#a94442
    class M1,M2,M3,Mn chain
```

So a sheet-2 stage pays a full build for every candidate it tries, about
an hour per conversation on the local model. That is not a design choice
waiting to be fixed; it is what those sheets mean.

### 9.3 Where the days actually came from

A stage's budget is 800 scored questions. Those questions get spent in two
very different ways:

- **Scoring an accepted rewrite on the practice set** costs 138 questions
  against memories that are already built and saved. Cheap: minutes.
- **One coaching round** costs as many questions as there are groups in
  the round, but each group is a fresh build of the child's memory. In a
  sheet-2 stage that is an hour per group.

The stricter gate ("the child must win on every group, not just on the
total") means fewer rewrites are accepted. That is the point of it. But
every rewrite that is *not* accepted leaves its 138 questions in the
budget, and the budget goes on being spent one coaching round at a time,
each round a set of hour-long builds. Make the rounds four groups wide and
each round is four hours.

```mermaid
flowchart TD
    subgraph Before["Stage 2 as run in November: lenient gate, 2 groups per round"]
        B1["5 rewrites accepted = 690 cheap questions"] --> B2["11 rounds x 2 builds = 22 builds"] --> B3["about 35 hours"]
    end
    subgraph After["Same stage with the strict gate and 4 groups per round"]
        A1["few or no rewrites accepted = almost nothing spent cheaply"] --> A2["up to 165 rounds x 4 builds = 660 builds"] --> A3["weeks"]
    end
    style B3 fill:#e6f4ea,stroke:#2e7d32
    style A3 fill:#f6e0e0,stroke:#a94442
```

The deterministic answering played no part in that arithmetic. If
anything it helps: with the wobble gone, a child that genuinely improves
the memory will clear the strict gate instead of losing to a bad answer
draw.

### 9.4 What to do about it

- For sheet-2, 3 and 4 stages, keep coaching rounds at two groups and
  give the run a **time cap** rather than trusting the question budget.
  A run that hits its cap still finishes properly: it re-scores its best
  candidates and writes its summary, and it can be resumed later with the
  same label and a higher cap.
- Use four-group rounds only with the sheet-1 shortcut, where a group
  costs minutes.
- The run plan now prints the worst case in builds before anything starts
  and warns if no cap is set.

## 10. How to read a stage's write-up

Each stage produces one page in [experiments/](experiments/README.md).
The parts worth looking at, in order:

1. **Which sheet was trained and what it started from.** The original, or
   a named earlier winner.
2. **The before/after text of that one sheet.** Since only one sheet
   changed, the whole change fits on a screen and can be read like a
   tracked-changes document.
3. **The honesty-check table.** One row overall, one per question type.
   Look at the range first, the average second.
4. **The verdict and why.** Kept or not, in a sentence.
5. **The cost.** Days of wall-clock, number of memories built.

A good outcome for the project as a whole is not "every stage kept". It
is four clear answers of the form "rewriting this sheet does / does not
help, by this much, at this cost".

## 11. Questions people ask

**Could a frozen sheet change by accident?** No. The training tool only
swaps in the sheets it asked the coach about, and every candidate's
frozen sheets are compared letter for letter with the seed before it is
allowed to run. A mismatch scores zero and never builds a memory. There is
also a check at the end of every stage that the winner's frozen sheets
are identical to the seed's, recorded in the stage's summary file.

**Why not just ask a strong AI to write better sheets directly?** Because
nobody knows in advance what "better" is for this librarian. The coach
only gets to see the consequences of a sheet after a whole conversation
has been filed and questions have been asked. That feedback loop is the
point.

**Why not train all four at once but for longer?** The first run was that
experiment. Its practice score went up and its exam score went down, and
the four simultaneous changes made it impossible to learn anything from
the failure. One sheet at a time is slower per improvement but every
result is interpretable.

**What if stage 1's winner fails the honesty check?** Stage 2 starts from
the original sheets instead, and the stage-1 write-up records what was
tried and why it did not transfer. Nothing is lost except the time, and
"rewriting the card-writing sheet alone does not help this model" is a
real finding.

**Does the coach see the exam conversations?** Never. They are only
opened when a stage is finished and a winner has been chosen.

**Can the order of the stages change?** Yes, it is a single list in the
code. The current order is a reasoned default (upstream first, then the
librarian's own order), not a rule.

**Did making answers deterministic make the run slower?** No. It changes
only the answering half, which is seconds per question, and it does not
touch how memories are built. The long run was a sheet-2 stage with wider
coaching rounds and a stricter gate, which together spent the budget on
hour-long builds instead of minute-long scorings. Section 9 walks through
it.

**Why can't the shortcut be used for sheets 2 to 4?** Because those sheets
describe relationships between a card and the cards already in the drawer,
and those relationships are built up message by message. Rewriting one
card's links in isolation would not reproduce what a real replay does.
Sheet 1 writes each card on its own, which is why the shortcut works there.

## 12. Glossary

- **Sheet / prompt.** An instruction text the AI model follows for one
  step. The four trained ones are write-the-card, decide, link, rewrite.
- **Card / note.** What the librarian files for one message: the message
  itself plus keywords, a one-line summary, tags and links to other cards.
- **Build.** Filing one whole conversation. The expensive unit.
- **Seed.** The set of four sheets a stage starts from.
- **Candidate.** Any set of four sheets the tool considers. In a stage,
  candidates differ from the seed in one sheet only.
- **Coach / reflection model.** The second AI model that reads failures
  and rewrites a sheet.
- **Practice conversations / validation.** The two conversations used to
  pick a stage's winner.
- **Exam conversations / test.** The three conversations locked away for
  the honesty check.
- **Honesty check / held-out comparison.** Winner versus original on the
  exam conversations, every question, paired, with an uncertainty range.
- **Frozen.** Held letter-for-letter identical to the seed for the whole
  stage.
- **Budget.** The amount of scoring a stage may do before it stops and
  names a winner.
