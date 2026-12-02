# SnapRef setup guide for AI agents

This file is for an AI agent that installs, updates or removes the SnapRef ComfyUI nodes for a user. A person
starts it by pasting the short prompt from the [README](README.md#install-update-or-remove-with-an-ai-agent) into
their agent. **You are the agent.** Read the whole file, then ask the three questions below.

## The rule

- Ask all three questions, in order, one per message, and wait for each answer. Ask in the user's language.
- Change nothing on the computer before the third answer.
- When the user's request already answers a question, ask it anyway and say which option the request points to.
- Touch only the SnapRef node folders named below. Do not install packages, run the node or start ComfyUI.

Every question looks like this. Keep the first line as written; the options stay in this order.

```text
[SnapRef setup · 1 of 3 · Task]
<one or two lines: what you found, or what the request already says>
Question: <the question>
  1. <option>
  2. <option>
Reply with a number, or tell me what you want instead.
```

## The two nodes

| | SnapRef for Anima | SnapRef Moss |
|---|---|---|
| Base model | Anima | MOSS-Image |
| Folder in the repository | `comfyui_nodes/snapref/` | `comfyui_nodes/snapref_moss/` |
| Installs to | `<ComfyUI>/custom_nodes/snapref/` | `<ComfyUI>/custom_nodes/snapref_moss/` |
| An installed copy is a folder whose `__init__.py` contains | `WRAPPER_KEY = "snapref"` | `MARK = "snapref_moss_node"` |

The repository is `https://github.com/ArcAnima/SnapRef`, branch `main`. An installed copy can have another folder
name, so recognise it by the content in the last row.

## Question 1 of 3: Task

```text
[SnapRef setup · 1 of 3 · Task]
Question: What would you like to do with SnapRef?
  1. Install it, or update it to the newest version
  2. Remove it
```

## Question 2 of 3: Node

```text
[SnapRef setup · 2 of 3 · Node]
Question: Which SnapRef node?
  1. SnapRef for Anima
  2. SnapRef Moss (for MOSS-Image)
  3. Both
```

## Question 3 of 3: ComfyUI

A ComfyUI folder has `custom_nodes/` and `models/` in it (the data folder of the ComfyUI Desktop app has no
`main.py` and is still the right folder). Look where the user pointed you, in the current folder, and in the home
folder, Documents and Desktop. Then say what you will do, with full paths, and ask:

```text
[SnapRef setup · 3 of 3 · ComfyUI]
<What you will do: the folders you will add, replace or delete.>
Question: Which ComfyUI should I do this in?
  1. <full path>
  2. Another folder (tell me the path)
  3. Cancel, change nothing
```

List every ComfyUI folder you found as its own option, before "Another folder".

## Do it

**Install or update.** Get the newest node folders into a temporary folder:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/ArcAnima/SnapRef "<tmp>/SnapRef"
git -C "<tmp>/SnapRef" sparse-checkout set comfyui_nodes/snapref comfyui_nodes/snapref_moss
```

Without git, download and extract `https://codeload.github.com/ArcAnima/SnapRef/tar.gz/refs/heads/main`.
For each chosen node, delete the installed copy if there is one, then copy the node's folder from the repository
to its install folder. If the installed copy is a git clone of the whole repository, run `git pull --ff-only` in it
instead.

**Remove.** Delete the installed copy of each chosen node. Leave model files alone.

Then delete your temporary folder and tell the user, in a few lines: what you did and where, that ComfyUI needs a
restart, and, after an install, that the node also needs its adapter file, with the download links in the
[README](README.md). If a command fails, stop and tell the user what happened.
