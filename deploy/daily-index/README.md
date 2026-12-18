# Scheduled index update

The scheduled index update keeps a search index close to the sources of every indexed package. It runs on two servers. The build server fetches each package, updates the declarations in place, describes the declarations that have no description, and sends a consistent copy of the database. The serving server embeds the descriptions it has not embedded before, builds the search indices, switches the backend to the new version, and keeps earlier versions for rollback.

Both runs are `python -m lean_explore.extract.daily`, started by a systemd timer, with one JSON settings file each. Neither run builds a package or runs Lake: the sources are only read.

Read "First run" before enabling a timer. The first run on a server that already serves an index is different from every later one, and is meant to be made by hand, with a person watching.

## How it works

### The build run

`build` does what `python -m lean_explore.extract --run-doc-gen4 --update --informalize` does, by calling the same steps, and adds a lock, limits, a version and a transfer. The run:

1. Takes a lock on the work directory, so two runs never overlap. A run that finds the lock held exits with status 75.
2. Reads the registry files (see Registry files) and installs their packages as the packages to extract.
3. Fetches each package's sources at the commit its ref names today. A package that cannot be fetched keeps the checkout it had, and the manifest names it under `details.not_fetched`. The run fails only if no package at all could be fetched.
4. Updates the working database in place, in one transaction. Packages at the commit of the last run are not read again. A declaration keeps its id, and keeps its description unless the text the description was made from changed. See "Keep one extraction up to date" in `docs/extraction-pipeline.md`.
5. Checks the limits, still inside that transaction. If the update would leave more declarations to describe than this run may send (see Limits on spending), the run fails here: the update is not committed, so no description is cleared, nothing is sent, and no version is made.
6. Describes the declarations without a description. A description made before from the same inputs is reused; the rest are sent to the model. A model that answers for only some declarations, or for none, does not stop the run.
7. Stops if nothing changed: every package is at the commit of the last version and the working database has no declaration or description that the last version lacks.
8. Holds the version if more than `max_undescribed_fraction` of the declarations lack a description: no version is made, the notification says how many are missing and why, and the run exits with status 3. The working database stays up to date, and the next run asks the model again.
9. Copies the working database with `VACUUM INTO` into `builds/<version>/lean_explore.db`, without embeddings, and writes `manifest.json` beside it: the commit of each package, the counts, and each file's size and SHA-256. The counts and the copy are made while the run holds the working database, so they describe the same state.
10. Deletes the oldest builds beyond `keep_builds`.
11. Sends the version with rsync into `<destination>/<version>/`: the files the manifest lists first, the manifest last. Nothing on the receiving side is deleted. A transfer that fails is retried by the next run, even when nothing else changed.

A version is named after the UTC time its build started, such as `20260115_023000`.

The counts in the manifest compare the version with the one before it, by declaration name: `added`, `removed`, `changed` (another source text, docstring, module or list of dependencies; a source link that only names a newer commit is no change), and `newly_described` (a description that is new or reads differently). `declarations`, `described` and `undescribed` are totals; an empty description counts as none. `sent` is how many declarations this run asked the model to describe, and `given_up` how many it no longer asks for.

### Limits on spending

Three settings bound what the model is asked, and a fourth what is shipped without it:

- `max_generated`: the most declarations one run may send.
- `max_generated_in_window`: the most that the runs of the last `window_days` days may send together, this run included. `state.json` keeps the count of each day. A run counts what it is about to send before the first request, so a run that dies has still been counted.
- `max_attempts`: how many runs may ask for one declaration's description. After that many runs without an answer the declaration is left out of later runs, until its source changes or `build --retry-descriptions` is given, and is counted under `given_up`.
- `max_undescribed_fraction`: the largest share of declarations that may lack a description in a version (step 8).

The limits count declarations, not requests, tokens or money: what a declaration costs depends on the model. Both limits are checked before the first request and before the update clears any description, so a night over the limit changes nothing and can be repeated with a higher limit. `build --max-generated N` replaces both limits for one run.

A new prompt version, or a database whose descriptions were stored without fingerprints (see `docs/extraction-pipeline.md`), makes every description stale. The limits then stop the run. Raising them for that run means paying to describe the whole index again, so find out why before doing it.

### The publish run

`publish` looks at the incoming directory, where each received version has a directory of its own name. The run:

1. Takes a lock on the index root. If an earlier run died while publishing, it first undoes what that run had done (see Interrupted runs).
2. Takes the newest received directory that has a manifest. It stops if that version is published already, is older than the live one, or is marked as failed and `--retry` is not given.
3. Counts the attempt, and asks `health_url` whether the backend serves the live version. If not, it stops without touching anything: a backend that is down, or a wrong URL, would make every switch look like a failure.
4. Copies the files the manifest lists into `staging/<version>` and checks each against its size and SHA-256. Links in the received directory are not followed.
5. Checks the database: the manifest must list it, it must hold the number of declarations the manifest states, and it must not hold fewer than `1 - max_shrink_fraction` of the live version's (`publish --force` accepts that).
6. Copies the `carry_forward` files from the live version (see What the backend reads).
7. Copies from the live version the embedding of every description it embedded, if the live version's manifest records the same embedding model and longest text; otherwise every description is embedded. Embeds the rest.
8. Builds the indices the extraction pipeline's index step builds: FAISS over the embeddings, BM25 over the names, the text index, and the additional embedding view when `LEAN_EXPLORE_EMBEDDING_VIEW_MODEL` is set.
9. Loads them as the backend does: FAISS with one vector per embedded description and a stored vector found by a search; both BM25 indices with one entry per declaration; the text index, whose fingerprint must be that of the database; the embedding view if there is one, or a refusal if `require_embedding_view` is set and there is none. Writes the manifest again, with the new files, the counts `vectors` and `names`, and the embedding model and dimension under `details.embedding`.
10. Flushes the version to disk, moves it into `versions/`, points `previous` at the old live version and `current` at the new one, each with an atomic rename, and flushes the index root.
11. Runs `switch_command` and waits until `health_url` reports the new version. If anything fails after the links moved, it puts the links back, deletes the new version, runs the switch command again, waits until `health_url` reports the earlier version, and marks the version as failed. The notification says which of these happened: that the backend serves the earlier version again, or that it did not come back and needs attention.
12. Deletes the oldest versions beyond `keep_versions`, never `current` or `previous`, and the received copies older than the published one. A failure here is logged and does not affect the version.

The first version is different: with no earlier version there is nothing to go back to, so step 11 is skipped and the backend is left to you, unless `publish --switch-first` is given. See First run.

### Interrupted runs

The publish run keeps a journal, `publish-journal.json` in the index root, of the version it is publishing, the versions `current` and `previous` named before, and the step it completed: `intent`, `staged`, `indexed`, `moved`, `linked`, `switched`, `healthy`. It is written and flushed after each step and removed at the end. A version is published when it is in `versions/` and no journal names it.

A run that finds a journal undoes that publication before anything else. If the links had not moved, it deletes what was staged or moved, and the version is tried again. If the links had moved, the backend may be on the new version: the run puts the links back, runs the switch command, waits for the earlier version to be reported, marks the version as failed and tells you once.

Every attempt on a version is counted before it starts. A failure before the links move is repeated by the next run, with exit status 4 and no notification, up to `max_attempts`; the last one marks the version in `failed/` and notifies. A run that is killed every time, and so can leave no other trace, reaches the same limit. A failure after the links moved marks the version at once, because repeating it would restart the backend again. A manifest that cannot be read is marked by its content and reported once. A marked version is left alone until `publish --retry`.

### The switch and the health check

Serve the index through the `current` link: start the backend with `LEAN_EXPLORE_DATA_DIR=<index_root>/current`. The package resolves that link once, when it is imported, so a running process stays on the version the link named when it started, and every file it opens later comes from that version. Moving the link changes nothing for a running process.

`switch_command` is therefore a command of yours that makes the backend start again on `current`: a restart, or a rolling replacement of its workers if requests must be answered throughout. Without a switch command the new version is served when the backend next restarts.

`health_url` must answer 200 while the backend can serve. To tell the process that loaded the new version from the one that was running before, its answer must also be a JSON object with a field, `index_version` unless `health_version_field` names another, holding the name of the version directory the backend reads. That is the last component of the resolved data directory:

```python
from lean_explore.config import Config

@app.get("/health")
def health():
    return {"status": "ok", "index_version": Config.DATA_DIRECTORY.name}
```

The backend loads FAISS and BM25 at its first query, so a health endpoint that also runs one search says more than one that does not.

Setting `health_version_field` to `null` accepts any answer with status 200. That is weaker in a way that matters: if the switch command returns before the old process has stopped, the old process answers, and the publication passes without the new version ever having been served. Use it only with a switch command that returns after the new process is up.

Without a `health_url` nothing is checked, and a rollback is reported as unverified.

### What the backend reads

A published version holds the database, the FAISS index and its id map, both BM25 indices and their id map, the text index, the embedding view if one was built, the `carry_forward` files and the manifest. The publish run loads each of the indices before it switches.

The tree ranker's model (`tree_ranker.txt` by default, with its metadata) is not made by the build. If the backend reads it from the data directory, list it under `carry_forward`: each listed file is copied from the live version into the new one, compared with the original, and listed in the manifest, and a version is refused if the live version does not have it. The first version gets the files from the directory you adopt. If the backend reads the model from somewhere else (`LEAN_EXPLORE_TREE_MODEL`), nothing needs carrying. If the tree ranker reads an embedding view, set `LEAN_EXPLORE_EMBEDDING_VIEW_MODEL` in the publish run's environment and `require_embedding_view` in its settings. A backend that cannot load these does not fail its health check: it logs "Tree styles disabled" and answers with another ranking.

### Notifications

A run that fails for good, is held, or makes a new version runs `notify_command` with three variables in its environment: `LEAN_EXPLORE_INDEX_STAGE` (`build`, `publish` or `rollback`), `LEAN_EXPLORE_INDEX_STATUS` (`success`, `held` or `failure`) and `LEAN_EXPLORE_INDEX_SUMMARY` (the error, or the run's JSON summary). The command gets 60 seconds, and its failure never fails the run. `notify.example.sh` writes to the journal; replace its body with a mail or chat call.

`notify_command` and `switch_command` are run with a small environment: `PATH`, `HOME`, `USER`, `LOGNAME`, `LANG`, `LC_ALL`, `TZ`, `XDG_RUNTIME_DIR` and `DBUS_SESSION_BUS_ADDRESS`, and nothing else of the run's, so a provider key in the run's environment does not reach them. Whatever else they need goes into the scripts.

A run that is killed, runs out of memory or times out cannot notify. The units therefore name an `OnFailure=` unit, `lean-explore-index-failure@.service`, which calls the notification script with the failed unit's name. The example script stays silent when the unit's exit status is 1 or 3, which the run has reported itself.

### Layout on disk

The build server's work directory:

```
<work_directory>/
  lean/<package>/source/        clone at the commit of the last run
  lean/fetch-report.json        which packages the last run fetched, and why not the others
  extraction/lean_explore.db    working database, updated in place
  builds/<version>/             lean_explore.db and manifest.json
  state.json                    last version, what it was read from, last version sent, declarations sent per day
  .run.lock
```

The serving server's index root:

```
<index_root>/
  incoming/<version>/    received versions
  staging/<version>/     version being embedded and indexed
  versions/<version>/    published versions
  current -> versions/<version>
  previous -> versions/<version>
  publish-journal.json   the publication in progress, if any
  publish-attempts.json  attempts made on the version being tried
  failed/<version>       marker of a version whose publication failed, with the reason
  .run.lock
```

## Files

| File | Purpose |
| --- | --- |
| `build.example.json` | Settings of the build run. |
| `publish.example.json` | Settings of the publish run. |
| `build-server/lean-explore-index-build.service`, `.timer` | Run `build` every day. |
| `build-server/index-build.env.example` | The build run's secrets and environment. |
| `serving-server/lean-explore-index-publish.service`, `.timer` | Run `publish` every 30 minutes. |
| `serving-server/index-publish.env.example` | The publish run's environment. |
| `build-server/`, `serving-server/lean-explore-index-failure@.service` | Report a unit that failed without reporting itself. |
| `notify.example.sh` | A notification command. |

Hosts, users and paths in these files are placeholders.

## Registry files

`registries` lists registry files, described under "Registry files" in `docs/extraction-pipeline.md`. `registry/packages.json` in this repository is the curated list. With no registry file, the packages built into the code are extracted.

The first file is the curated one and must be there and well formed. A later file that does not exist, or cannot be read, is left out with an error in the log. That is the hook for package discovery: list a second file, such as `discovered.json` in the work directory, and let a discovery step write it before the build. The build unit has a commented `ExecStartPre` line for that step. Packages of a later file are fetched only from the hosts in `registry_allowed_hosts`, with size limits, and cannot take the name or a module prefix of a curated package; a malformed entry is skipped and the others are used.

An entry of a registry file may come from a repository nobody has read. The build therefore only clones and reads a package: no Lake, no build script, no git hook. A package's `repo` must be an `https://` address unless `allow_file_urls` is set, which is meant for tests.

A package that is removed from the registry files is no longer fetched or read. Its declarations and its clone stay, and the log says how many there are, unless `prune_removed` is set: then they are deleted, provided that is no more than `prune_max_fraction` of the declarations in one run and every listed registry file could be read.

## Settings

A settings file is checked when a run starts. An unknown key, a missing one, a value of the wrong type or out of range, an enabled transfer without a destination: each is an error, and one message lists all of them.

### Build run

| Key | Default | Meaning |
| --- | --- | --- |
| `work_directory` | required | Directory of the clones, the working database, the builds and the state. |
| `registries` | `[]` | Registry files, the curated one first. |
| `allow_file_urls` | `false` | Accept `file://` repositories. |
| `registry_allowed_hosts` | `["github.com"]` | Hosts that packages of a later registry file may be fetched from. |
| `prune_removed` | `false` | Delete the declarations and clones of packages no longer in the registry files. |
| `prune_max_fraction` | `0.05` | Largest share of the declarations that is pruned in one run. |
| `keep_builds` | `3` | Built versions kept. |
| `informalize.enabled` | `true` | Describe declarations. |
| `informalize.provider` | `openrouter` | `openrouter`, `codex`, `codex-server` or `claude`. |
| `informalize.model` | `null` | Model; `null` reads `LEAN_EXPLORE_INFORMALIZE_MODEL`, then the provider's default. |
| `informalize.reasoning_effort` | `null` | Reasoning effort, when the provider has one. |
| `informalize.group_size` | `8` | Declarations per request. |
| `informalize.max_concurrent` | `10` | Requests in flight. |
| `informalize.max_generated` | `100000` | Most declarations one run may send; `null` for no limit. |
| `informalize.window_days` | `7` | Days that `max_generated_in_window` counts over. |
| `informalize.max_generated_in_window` | `300000` | Most declarations the runs of the window may send together; `null` for no limit. |
| `informalize.max_attempts` | `3` | Runs that may ask for one declaration's description. |
| `informalize.max_undescribed_fraction` | `0.02` | Largest share of declarations without a description in a version. |
| `transfer.enabled` | `false` | Send each version. |
| `transfer.destination` | `""` | rsync destination of the incoming directory; required when sending. |
| `transfer.ssh_command` | `ssh -o BatchMode=yes` | The ssh command rsync uses. |
| `notify_command` | `null` | Command to run, as a list. |

Set `max_generated` a little above the largest day you expect, and `max_generated_in_window` above the largest week. Set `max_undescribed_fraction` above the share your index lacks today, which the first manifest shows as `undescribed`.

### Publish run

| Key | Default | Meaning |
| --- | --- | --- |
| `index_root` | required | Directory of the versions and the `current` link. |
| `incoming_directory` | `<index_root>/incoming` | Where versions are received. It must not be the index root, and a directory holding `versions` or `current` is refused. |
| `keep_versions` | `3` | Published versions kept. |
| `embedding_model` | `null` | Model; `null` reads `LEAN_EXPLORE_EMBEDDING_MODEL`, then the search engine's default. |
| `embedding_batch_size` | `250` | Texts per batch. |
| `embedding_max_seq_length` | `512` | Longest text, in tokens. |
| `embedding_devices` | `[]` | Devices to embed on, as for `--embedding-devices`; empty picks one. |
| `reuse_embeddings` | `true` | Copy embeddings from the live version when it records the same model. |
| `carry_forward` | `[]` | Files, by path inside a version, copied from the live version into each new one. |
| `require_embedding_view` | `false` | Refuse a version without an additional embedding view. |
| `max_shrink_fraction` | `0.1` | Largest share of the live version's declarations a new version may lack. |
| `max_attempts` | `3` | Runs that may try to publish one version. |
| `switch_command` | `null` | Command that makes the backend load `current`, as a list. |
| `health_url` | `null` | URL that answers 200 when the backend serves. |
| `health_version_field` | `index_version` | Field of the health answer naming the served version; `null` accepts any 200. |
| `health_timeout_seconds` | `900` | How long the backend may take. |
| `notify_command` | `null` | Command to run, as a list. |

## Commands

| Command | Options | What it does |
| --- | --- | --- |
| `build SETTINGS` | `--force`, `--max-generated N`, `--allow-undescribed`, `--retry-descriptions` | Fetch, update, describe and send. Prints a JSON summary: `status` (`built`, `unchanged` or `held`), the version and the counts. |
| `publish SETTINGS` | `--retry`, `--force`, `--switch-first` | Embed, index and switch to the newest received version. Prints `status` (`published` or `nothing`), the version and the counts. |
| `adopt SETTINGS DIRECTORY` | `--as VERSION`, `--copy` | Make an existing index directory the first version: check its indices, write its manifest, move it into `versions/` and point `current` at it. `--copy` leaves the original. |
| `rollback SETTINGS` | `--to VERSION`, `--no-switch` | Make the previous version, or a named kept version, live again, run the switch command and wait until the backend reports that version. |
| `status SETTINGS` | `--verify` | Show the live, previous and kept versions; with `--verify`, check the live version's files against its manifest. |

The group option `--verbose`, before the command, logs debugging output.

`build --force` makes a version even when nothing changed. `--max-generated N` replaces both limits for one run. `--allow-undescribed` makes a version however many declarations lack a description. `--retry-descriptions` asks again for the declarations that were given up on.

`publish --retry` publishes a version marked as failed. `--force` accepts a database that lost more declarations than `max_shrink_fraction`. `--switch-first` runs the switch command and the health check for the first version too.

`rollback` takes the publish lock, so it waits for no run and exits with 75 if one is in progress. It accepts only a version that `status` lists. If the backend does not follow, the links stay on the version asked for, the notification says so, and the exit status is 1.

The exit status is 0 when the run succeeded or had nothing to do; 1 when it failed, which `notify_command` was told; 3 when a build was held; 4 when an attempt to publish failed and will be repeated; and 75 when another run holds the lock. The units treat 75, and for publish 4, as success.

### Running a command by hand

A command run from your shell does not have the unit's user, environment file or limits. A `publish` without the environment file embeds with another model, on another GPU, and without the embedding view; a `build` without it uses the provider's default model and has no key. Run a stage as its unit:

```bash
sudo systemctl start lean-explore-index-publish.service     # the unit as it is
journalctl -fu lean-explore-index-publish.service
```

and a command with options through `systemd-run`, with the unit's user and environment file:

```bash
sudo systemd-run --pty --wait --collect \
  --uid=backend-user \
  --property=EnvironmentFile=/etc/lean-explore/index-publish.env \
  /srv/lean-explore/engine/.venv/bin/python -m lean_explore.extract.daily \
  publish /etc/lean-explore/index-publish.json --retry
```

`status` reads only the links and may be run directly. `rollback` and `adopt` need the user, and `adopt` and `publish` the environment file.

## Install on the build server

1. Create the system user `lean-index` with its home in the work directory, which it owns.
2. Clone this repository, create a virtual environment in it and run `pip install -e .`. Install the source parser as "Packages without a build" in `docs/extraction-pipeline.md` describes.
3. Copy `build.example.json` to `/etc/lean-explore/index-build.json` and set the paths, the limits and the transfer destination. Leave `transfer.enabled` false for now.
4. Copy `build-server/index-build.env.example` to `/etc/lean-explore/index-build.env`, set the key and the model, and make the file readable by root and the `lean-index` group only.
5. Create an SSH key for the transfer, readable by `lean-index` only, and record the serving server's host key in the `known_hosts` file the settings name.
6. Copy `notify.example.sh` to `/etc/lean-explore/notify.sh` and replace its body.
7. Copy the units and the timer from `build-server/` to `/etc/systemd/system`, set their paths, and run `systemctl daemon-reload`. Do not enable the timer yet.

## Install on the serving server

1. Choose the index root, owned by the user the backend runs as. The publish run runs as that user, and the build server's transfer logs in as that user.
2. Clone and install the package as on the build server, with the PyTorch build for the server's GPU. The parser is not needed.
3. Create `<index_root>/incoming`, and allow the build server to write there only: add its public key to that user's `authorized_keys` with `command="rrsync -wo -munge <index_root>/incoming",restrict`. `-wo` makes the key write-only; `-munge` makes rsync defuse symbolic links it is sent, so a link cannot be planted in the incoming directory. The publish run does not follow links there either. The destination in the build settings is then `backend-user@serving-host:`, with nothing after the colon: with `rrsync`, a path there is taken relative to the incoming directory.
4. Copy `publish.example.json` to `/etc/lean-explore/index-publish.json` and set `switch_command`, `health_url` and `carry_forward`.
5. Copy `serving-server/index-publish.env.example` to `/etc/lean-explore/index-publish.env`.
6. Make the backend's health endpoint report the version it serves (see The switch and the health check), or set `health_version_field` to `null` and accept what that gives up.
7. Copy `notify.example.sh` to `/etc/lean-explore/notify.sh`, and the units and the timer from `serving-server/` to `/etc/systemd/system`. Set their paths, the user and the memory limits, and run `systemctl daemon-reload`. Do not enable the timer yet.

## First run

Do these in order, by hand, before enabling either timer.

1. **Adopt the index that is served today.** On the serving server, stop nothing yet. Run `adopt SETTINGS <directory of the current index> --copy` as the backend user with the publish environment file (see Running a command by hand). It loads and checks the indices, writes a manifest that records the embedding model of your settings, which must be the model that index was embedded with, and points `current` at the copy. Without this step there is no version to go back to, no embedding to reuse, so every description is embedded again, and no file to carry forward.
2. **Move the backend onto `current`.** Start it with `LEAN_EXPLORE_DATA_DIR=<index_root>/current`. Check that it returns the results it returned before, including the tree styles if you serve them: its log must not say "Tree styles disabled".
3. **Check the health URL.** It must answer 200 with the adopted version in `index_version` now, and must fail while the backend is stopped. Time one run of `switch_command` by hand and set `health_timeout_seconds` above the time the backend takes to come back.
4. **Seed the build server.** Copy the database of the served index to `<work_directory>/extraction/lean_explore.db`. Its declarations keep their ids, and its descriptions are kept where the update finds them current. A database whose descriptions have no rows in `informalization_inputs` gets all of them cleared; the limits stop that run, and that is the time to decide whether to pay for the whole index.
5. **Find out what a run would send.** Run `build SETTINGS --max-generated 0` with the transfer disabled. It fetches and parses, changes nothing, and fails with "N declarations need a description". Choose the limits from N.
6. **Build once**, with the limits you chose, as the unit: `systemctl start lean-explore-index-build.service`. If the first run has to describe much, it may outlast `TimeoutStartSec`; raise it with a drop-in for that run. Read `builds/<version>/manifest.json`: `declarations` against the served index, `undescribed`, and `details.not_fetched`.
7. **Check the transfer key.** From the build server, as `lean-index`, confirm that the key can neither list nor write outside the incoming directory. Then enable `transfer` and start the build unit again; it sends the version it built. On the serving server, `<index_root>/incoming/<version>/manifest.json` must exist. If the files arrived somewhere else, such as a directory below `incoming` named after a path, the destination is wrong; nothing was deleted, and `publish` will keep answering `nothing` until it is fixed.
8. **Publish once by hand**, as the unit or through `systemd-run`, with a second shell ready to run `rollback`. Watch the journal. Afterwards check `status --verify`, the manifest's `vectors` and `names` against `declarations`, that `previous` is the adopted version, and a few real queries, including for declarations that were added.
9. **Roll back and forward once**, on purpose: `rollback`, check the backend, `rollback` again.
10. **Enable the timers.** After the first two nights, read both journals for a run that ended without its JSON summary line, and look for a notification from the failure unit.

## Operate

- Show the live, previous and kept versions: `status SETTINGS`; add `--verify` to check the live files.
- Go back to the previous version: `rollback SETTINGS`. A second rollback undoes the first; `--to VERSION` picks any kept version. The version rolled back from is not published again by itself.
- Publish a version again after fixing what made it fail: `publish SETTINGS --retry`. The reason is in `failed/<version>`.
- Allow a run that stopped at a limit: `build SETTINGS --max-generated N`.
- Ship a held version anyway: `build SETTINGS --allow-undescribed`. Ask the model again for what it failed on: `build SETTINGS --retry-descriptions`.
- Change the embedding model: change it for the backend and the publish run together. The next publication sees that the live version records another model and embeds every description; nothing else needs setting.
- Run either stage now: `systemctl start lean-explore-index-build.service` or `systemctl start lean-explore-index-publish.service`.
- Read the logs: `journalctl -u lean-explore-index-build` and `journalctl -u lean-explore-index-publish`.
- Stop the updates: `systemctl disable --now` the timer. The live version stays.

## Limits

- Declaration names are unique across packages. When two packages define the same name, the package that has it keeps it; the update logs how many declarations of the other were skipped.
- FAISS trains at least 256 lists, so a version needs at least 256 embedded declarations.
- The build run cannot be previewed in full: the update changes the working database. `build --max-generated 0` shows what would be sent without changing it; use a copy of the work directory to try anything else.
- The serving server needs room for `keep_versions` versions, the received copies and the staging copy.
- A working database started from a published one carries its embeddings. Each version's copy drops them again, which costs time, not correctness.
- The limits count declarations. They do not know prices.
- Whether the backend can rank with a carried-forward tree model is not checked by the publish run, only that the file is the one the live version has.
