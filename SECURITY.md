# Security policy

## Supported versions

Only the latest commit on `main` is supported, used with the runtime version pinned in
[README.md](README.md) section 2.5 (LookAtMyQuant 0.7.0, commit `42cd339`). Fixes are not backported.

## Reporting a vulnerability

**Please don't report security problems in a public issue, discussion or pull request.**

- **While this repository is private**, only invited collaborators can see its issues. Open an issue
  whose title starts with `[security]`, or contact the maintainer directly.
- **If the repository becomes public**, use GitHub's private vulnerability reporting: the **Security**
  tab → **Report a vulnerability**. Only the maintainers will see it.

Please include:

- what the problem is and what an attacker could do with it;
- the steps or a small proof of concept to reproduce it;
- the affected files, and the commit you tested;
- your setup (Windows version, GPU, how you started the model or server).

This is a personal project maintained in spare time, so there is no guaranteed response time. Reports are
acknowledged as soon as possible, and you'll hear what will be done and when a fix lands. You're welcome
to be credited in the fix's commit message; say if you'd rather stay anonymous.

## Scope

**In scope:** the code in this repository:

- the Windows launcher and its patches (`run_lamq_windows.py`), including the build environment it loads
  (Visual Studio `vcvars64.bat`) and the CUDA code it compiles;
- the speed and memory patch (`lamq_split_fast.py`), including the system RAM it locks and shares with
  the GPU;
- the chat, prompt and drafting scripts (`chat_qwen.py`, `prompt_qwen.py`, `qwen_draft.py`) and the
  `.bat` launchers;
- anything in this repo that would leak files, prompts or chat history off the machine, or let another
  computer use the model server.

**Out of scope** (report these to the project concerned):

- the LookAtMyQuant runtime itself, including its built-in server, unless a patch in this repo makes it
  less safe. Report runtime problems to its authors on GitHub
  (`ShinMegamiBoson/lookatmyquant`);
- PyTorch, Triton, NVIDIA drivers, CUDA, or the Python packages listed in the README;
- the model weights and what the model says: wrong, biased or harmful answers are a model-quality issue,
  not a security vulnerability in this repo.

## Using this project safely

These aren't vulnerabilities, but they are the easiest ways to get hurt:

- **Keep the model server on this computer.** `start_qwen_server.bat` and `qwen_draft.py` start the
  server on `127.0.0.1:8080`, reachable only from this PC. The server has no user accounts. If you ever
  serve it on your network (`--host`), the runtime requires an API key (`LAMQ_API_KEY`). Don't forward
  the port to the internet.
- **`qwen_draft.py` sends your prompt and every `--file` to the server at `QWEN_URL`.** It defaults to
  this PC. If you point it anywhere else, those files leave your machine. Never attach files containing
  passwords, keys or personal data.
- **Treat model output as untrusted.** This is a heavily compressed model, and text you paste in (news
  articles, web pages, emails) can steer what it says. Review and test generated code before running it,
  never run it with administrator rights, and don't let its answers trigger real actions such as orders,
  payments or file deletion without a person checking first.
- **Get the weights and runtime only from the sources in the README:** the Hugging Face model named in
  section 3, and the runtime at the pinned commit in section 2.5. Keep `HF_HUB_OFFLINE=1` set (the
  launchers do this) so nothing is downloaded at run time.
- **Your chats are stored in plain text.** `chat_qwen.py` appends every exchange to `chat_history.txt`
  (set `HISTORY_FILE = None` to turn this off). Git ignores that file; don't force-add it, and don't
  share it.
- **The compiled CUDA kernel is cached in your user profile** (the `torch_extensions` folder; the path is
  in CLAUDE.md) and is loaded on later runs. Anyone who can write to your user profile could replace it,
  so treat that folder like the rest of your user account. Delete it to force a clean rebuild.
- **Keep secrets out of the repository.** Don't commit API keys, tokens or personal data; see
  [CONTRIBUTING.md](CONTRIBUTING.md).
