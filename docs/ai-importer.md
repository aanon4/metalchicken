# AI importer: design

Status: **agreed with Tim on 2027-01-01; work started with step 1 of section 12.**

Points marked **(agreed)** were settled in discussion. Everything else is a proposal.

## 1. What it is for

Anyone with the app can add a new kind of model without waiting for a developer **(agreed)**.

Today `metalchicken import` can describe a model if the engine already has every part it needs. If a part is missing, it stops. The AI importer carries on from there: an AI writes the missing part, the Mac builds it, and our checks decide whether it is right.

**In scope**
- Text models for which working code exists: in `transformers`, or published by the maker or someone else **(agreed: both routes from the start)**.
- New kinds of layer, new ways of wiring layers together, new weight formats, and new tokenizer or chat formats.

**Not in scope**
- Sharing between users. Others get a model only when a new version of MetalChicken ships with it **(agreed)**.
- Images and sound, training, and clusters of Macs.
- Matching the speed of a hand-tuned model. Correct comes first.

**What a user needs:** the app, Apple's Command Line Tools (1.3 GB installed; Xcode is not needed), an AI to do the work (an account or a local model), and disk space for the model and its reference.

## 2. What the user sees

1. They enter a model's name from Hugging Face.
2. MetalChicken tries the existing importer. If a plain recipe is enough, it finishes there, with no AI.
3. Otherwise it says what is missing, which reference it found, which AI will be used, what will be sent to it, and asks for a spending or time limit.
4. It works through the import, showing the current step, which layers match so far, and the cost to date. It can be stopped and continued later, also with another AI.
5. The model appears in the list marked **Checked** or **Unverified**, with the reason, a test report, and an Open Folder button.

The same from the command line: `metalchicken import ORG/NAME --ai`.

## 3. How it fits together

```
 app / command line
        |
   importer  ------------------->  the AI (OpenAI-style API or Claude's own)
   | owns the loop, the limits,
   | the log and the checks
   |
   |-- workspace: recipe, new modules, notes        written by the AI
   |-- build: Apple's Command Line Tools
   |-- reference: transformers or the maker's code, as its own program
   |-- the new engine, as its own program
```

Four rules shape the rest:

1. **The AI adds and never edits (agreed).** It builds on the shipped modules and kernels. Our files are not in its workspace.
2. **The AI does not mark its own work.** The checks are ours, and it cannot change them.
3. **Smallest change first.** A recipe, then a new module, then new wiring, then a new format.
4. **Everything stays readable (agreed).** Source, report and log are kept.

## 4. The engine as reusable modules

### Where we are

The GPU side is close: 72 kernel files that already stand alone and are compiled while the app runs. Serving, chat formats, tokenizers, downloads, conversion and recipes are also fairly separate.

The middle is not. The kinds of layer are a fixed list (`Model.Mixer`), and 11 files switch on it: building the step, saving state, undoing wrong guesses, loading, conversion and more. `buildHybridSegments` decides how layers are wired. Most building blocks are private to the library.

### What changes

Each kind of layer becomes a module that answers for itself, so the rest of the engine no longer needs to know which kinds exist. A sketch, not final:

```swift
public protocol LayerModule {
    /// Name used in recipes, and its options there.
    static var name: String { get }
    init(options: ModuleOptions, weights: WeightReader, ops: Ops) throws

    /// What it remembers for each chat: rows by position, state carried from token to token, or both.
    var state: [StateSpec] { get }
    /// Scratch it needs for a step of this many tokens.
    func scratch(tokens: Int) -> [BufferSpec]
    /// Adds its GPU work: input rows in, output rows out, for every chat in the step.
    func encode(_ step: LayerStep) throws
    /// Whether a wrong guess can be undone. No: that model runs without guessing ahead.
    var canUndo: Bool { get }
}
```

Because a module declares its state, the engine can save, restore, pause and grow it without knowing what it is. `Session.stateRegions` already treats saved state as a plain list of buffers, so the idea fits what is there.

Models get a matching piece for **wiring**: what joins the residual and when, blocks side by side, repeated layers. Most models use the standard one.

Our own layers move onto the same protocol. That is the proof it is good enough.

**Must hold afterwards:** every test model and kernel setting gives exactly the same bits, and speed is unchanged within measurement noise. The fast paths that reach across layers (for example hyper-connections writing rows the next block reads) stay, as options a module may support. This is the hardest part of step 1.

### What the AI can reuse

| Group | Examples | Use |
|---|---|---|
| Services | several chats at once, saved chats, sampling, guessing ahead, chat formats | as they are |
| Layers | attention, MLA, DeltaNet, Mamba2, experts, plain MLP | as they are, or as a pattern |
| Building blocks | large multiplications, norms, positions, activations, convolutions, adding and scaling | combined into new layers |
| Wiring | standard, parallel blocks, loops, hyper-connections | as is, or its own |
| Weights | BF16, F32, 4-bit, MXFP4, downloads, conversion | as is, or a new format |

New modules call the large multiplications through the same interface as ours, so they get the fast versions where the sizes allow. Only what is truly new starts slow.

## 5. Describing the modules to the AI

Every public module has a **card**, kept beside its source:

- **What it computes**, as plain maths
- **Inputs and outputs**, with sizes
- **Weights** it expects, by name and shape
- **State** it keeps, and how it is saved and undone
- **Options**, and which known models use each
- **Rules** it keeps, such as the same result for a chat whatever runs beside it
- **When not to use it**, and the nearest alternative
- **A small complete example**

An **index** of one line per module comes first. The AI reads the index, then opens only the cards it needs.

Two more documents go with them: **how to write a module**, including the GPU traps we have already hit, and **two worked examples** of models added from start to finish.

**Keeping them true:** our tests build and run every example, and fail if a public module has no card or a card names an option that no longer exists.

## 6. The AI connection

**Both APIs (agreed):** the OpenAI-style chat format, which local engines also speak, and Claude's own. Internally the importer has one form for messages and tool calls, with a small translator for each.

Claude also offers an OpenAI-compatible address. Anthropic's documentation points to its own API for the full feature set, and names prompt caching there. Caching matters here, since each turn resends the whole conversation, so Claude gets its own translator.

**Settings:** address, model name, and a key kept in the keychain. A local model needs no key. The actual request format is checked against current documentation when it is built.

**What the AI may do.** It gets these tools and no others. There is no general command line.

| Tool | Does |
|---|---|
| `list_modules`, `read_card`, `read_module` | the index, a card, a shipped module's source |
| `read_model` | config, tensor names and shapes, chat template |
| `read_reference` | the reference's source files |
| `list_files`, `read_file`, `write_file`, `edit_file` | its own workspace only |
| `build` | compiles; returns errors |
| `run_checks` | runs a stage of the checks; returns the first layer that differs, and by how much |
| `compare_values` | a named value inside a layer, ours against the reference |
| `note` | keeps a finding for later |
| `give_up` | stops, saying what is in the way |

**Long imports:** when the conversation grows too long, it starts afresh from the notes, the files and the latest check results. These are on disk, which is also how a stopped import continues.

**Local models:** only one large model fits in memory on many Macs. The tiny test models fit beside the AI. For the check on the real model, the importer unloads the AI, runs the check, and loads it again.

**First, a short test:** a small known task tells the user whether their chosen AI is likely to manage.

**What leaves the Mac:** the model's config and tensor names, the reference code, our cards, and the AI's own work. For a public model all of it is public, apart from our cards and source. For a model from a folder on the Mac, the importer says so and asks first.

## 7. The reference

The checks are only as good as what they compare with.

| What exists | What we do | Best possible result |
|---|---|---|
| `transformers` knows it | as today: a tiny random model of the same class | Checked |
| Two separate working versions | run both on the same tiny model; they must agree | Checked |
| One working version that runs | run it directly as the reference | Checked |
| Code that can only be read | the AI writes a plain PyTorch version from it | Unverified |
| Nothing | stop, and say so | none |

For Dory2 we read one version, wrote a plain copy and compared it with a second. The AI follows the same route when the maker's code cannot give us values layer by layer: it writes the plain copy, and **the copy must agree with the maker's running code** before it counts.

Running other engines (vLLM, llama.cpp and so on) is the least predictable part. Each is built differently, and some need hardware a Mac does not have. The first version supports PyTorch code and llama.cpp. Others are added as needed.

## 8. What counts as checked

All four are needed **(agreed)**:

1. **Tiny model:** every layer matches the reference.
2. **Engine rules:** the same answer however the prompt is cut up, beside other chats, and after saving and resuming.
3. **Real model:** scores and chosen words match on a short and a long prompt.
4. **Text:** tokenizer and chat format match exactly.

Details:
- Comparisons use the engine's most accurate settings. Limits are those of today's importer on the tiny model (1e-4, or 1e-3 of the value), and those of our own model tests on the real one.
- **Hidden cases:** the final check also uses a tiny model with other random weights and other sizes, which the AI never sees. This catches code written to fit one example.
- Rule 2 allows rounding differences where our own models have them: a different way of cutting a prompt may round differently. Other chats and resuming from a saved state must change nothing at all.
- The real-model reference runs one layer at a time, as ours do now. For large models it has taken from minutes to an hour.

**Unverified models may be used, clearly marked (agreed).** The mark says why: no independent reference, the real model did not fit, or a step was skipped. A model that *fails* a check is not "unverified". It is unfinished, and is not offered for use.

If the code is edited afterwards, the app notices, rebuilds it and removes the mark until the checks pass again.

## 9. Where things are kept

```
~/Library/Application Support/MetalChicken/Imported/<model>/
    README.md      what is new, in plain words, and which modules it uses
    recipe.json    the model's description
    instance.json  where it came from: name, exact revision, licence
    Sources/       new Swift code, commented
    Kernels/       new GPU code, commented
    reference/     the plain reference, if one was written
    report.json    every check, how close it came, why anything is unverified
    log/           what the AI tried, what failed, what it cost
    build/         the built engine
```

The API key never appears in any of it. Weights stay in the Models folder, as now.

## 10. Running an imported engine

It is a **separate program**, holding the shipped library plus the new code. The app starts it when the model is chosen. If it crashes, the app carries on.

- **The line between the two** is one we already have: `GenerationBackend`, which deals only in token numbers. The web server, chat formats and text stay in the app's helper; the engine only generates.
- **The connection** is a private channel handed to the program as it starts, so it needs no network access.
- **One thing to solve:** answers forced into a format (JSON, tool calls) decide the allowed tokens on the server's side today. Either those lists cross the channel, or the engine gets the format's description. To be settled in step 3.
- **Memory:** it follows the same rule as our own models, one large model at a time.

**Building:** the importer writes the package file, never the AI, since a package file can run code during a build. A full build of our engine took about 50 seconds here. Later builds should only compile what changed.

**Apple's Command Line Tools, not Xcode (agreed).** Tested on 2027-01-01: today's engine builds with them alone in 58 seconds, and the result runs Gemma 3. They are enough because our kernels are compiled while the app runs. If they are missing, the importer offers Apple's own installer. Apple's test framework is unreliable without Xcode, so our checks are an ordinary program.

**The engine's source ships with the app (agreed).** The importer builds from it, and the AI can read it. Its files are checked against the shipped version before each build, so that an import never rests on a changed engine.

**When the app is updated:** the new code is rebuilt against the new modules, and checks 1 and 2 run again. If that fails, the old build keeps working, as it contains its own copy of the library, and the app says the model needs importing again.

## 11. Safety

**Locking programs down is nice to have, not essential (agreed).** The first version goes without. What that means: the maker's code and the new engine run with the user's own rights, like any program they download and start. They could read the user's files or use the network, and nothing in macOS would stop them.

What we do in any case:

- **Ask before running a maker's code.** The importer shows where it comes from and the exact revision, and runs it only after a yes. `transformers` is a fixed version, checked when installed, and needs no question.
- **The AI has only its tools.** It cannot run commands. It can write code that is then built and run, so the importer refuses the obvious: code that starts programs, opens network connections or reads files outside the model's folder. This catches mistakes and crude tricks, not a determined attacker.
- **The AI's key is not passed on** to any program the importer starts.
- **Separate programs** for the reference and the new engine, so that either can be stopped.
- **Downloads are the importer's job.** Other programs are started with downloading switched off, which they could ignore.
- **Text in a model's files may try to mislead the AI.** The tools above limit what that can achieve, and it cannot change the checks.
- **Memory is the main danger.** Too much locked memory has crashed this Mac twice. Free memory is checked before a start, and a program over its limit is stopped.
- **The GPU:** macOS stops work that takes too long. We once saw a hang it did not clear, which ended when the program was stopped, so the app stops an engine that no longer answers. Apple's GPU checking is on during the tiny-model checks, to catch reads and writes outside a module's own memory.
- **Limits:** the user's spending limit, or a time limit for a local model. It also stops when several attempts in a row bring no layer closer, and says which one is in the way.

**Later, if it proves practical:** lock both programs down so that they see only their own files and no network. Two ways to try: Apple's App Sandbox, and the older `sandbox-exec`, which needs no special signing but is marked as outdated. Whether the GPU works inside a program we build on the spot is open: App Store apps do use it while locked down, but a developer reports trouble with a similar setup. Nothing in this design stands in the way of adding it.

## 12. Order of work

**(Order agreed.)** Each step ends with something we can look at, and we can stop after any of them.

| | Step | Done when |
|---|---|---|
| 1 | Open up the middle of the engine | all our layers are modules; every test gives the same bits; same speed |
| 2 | Cards, index and guide | every example builds and runs in our tests |
| | **Trial A** | see below |
| 3 | Engine as its own program | a hand-written test module, built with the Command Line Tools, is served by the app, and the app survives its crash |
| 4 | Checks for both routes | models we have pass; deliberately broken copies fail |
| 5 | The AI loop | both APIs, tools, limits, log, stop and continue |
| 6 | **Trial B** | whole imports, with known models' parts hidden |
| 7 | In the app | the screens in section 2 |

**Trial A** comes early so that we learn cheaply whether the idea works. An AI gets the cards and a reference, and must rebuild a layer we removed:
1. **Mamba2.** A fair start, but an AI has probably seen it before.
2. **An invented layer** that exists nowhere else. This is the real test, because future models will be new to the AI as well.

It is done by hand, without the importer. If the AI fails, we improve the cards and try again, or stop there. It also gives the first real figures for cost.

**Trial B** repeats our own history: Granite 4.0, Falcon-H1, gpt-oss and Dory2, with the relevant modules hidden.

Steps 1 and 2 are useful even if the AI never works: adding a model by hand becomes simpler.

## 13. What could go wrong

| Risk | What we do |
|---|---|
| The fast paths do not fit a clean module | keep them as options; stop step 1 if speed or bits change |
| The AI cannot write correct GPU code from cards | Trial A, before the costly steps |
| Code from a maker or the AI does harm | ask first, limited tools, simple code check; lock-down later if practical |
| Other people's reference code does not run on a Mac | start with PyTorch and llama.cpp; else unverified |
| Imports cost more than people will pay | a limit set beforehand; figures from both trials |
| A subtle mistake passes the checks | hidden cases, long prompts, the real model |
| An update breaks imported models | the old build keeps working |

## 14. Decided on 2027-01-01, and left for later

- **The source ships with the app.** See section 10.
- **Built-in support for a model someone has imported:** the app offers to switch, and never switches by itself. The imported engine and its folder stay until the user deletes them.
- **Lock-down:** nice to have. See section 11.
- **Apple signing for giving the app to others:** left for later. The app is signed with a free personal account, which is fine on this Mac.

No open questions at present.
