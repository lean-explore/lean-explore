# Scheduled index update

The scheduled index update keeps a search index close to the sources of every indexed package. It runs on two servers. The build server fetches each package, updates the declarations in place, describes the declarations that have no description, and sends a consistent copy of the database. The serving server embeds the descriptions it has not embedded before, builds the search indices, switches the backend to the new version, and keeps earlier versions for rollback.

Both runs are `python -m lean_explore.extract.daily`, started by a systemd timer, with one JSON settings file each. Neither run builds a package or runs Lake: the sources are only read.

## How it works

### The build run

`build` does what `python -m lean_explore.extract --run-doc-gen4 --update --informalize` does, by calling the same steps, and adds a lock, a limit, a version and a transfer. The run:

1. Takes a lock on the work directory, so two runs never overlap. A run that finds the lock held exits with status 75.
2. Reads the registry files (see Registry files) and installs their packages as the packages to extract.
3. Fetches each package's sources at the commit its ref names today.
4. Updates the working database in place. Packages at the commit of the last run are not read again. A declaration keeps its id, and keeps its description unless the text the description was made from changed. See "Keep one extraction up to date" in `docs/extraction-pipeline.md`.
5. Describes the declarations without a description. A description made before from the same inputs is reused; the rest are sent to the model. If more than `max_generated` declarations would be sent, the run fails here, before the first request, and makes no version. The declarations are up to date by then, so a run with a higher limit carries on from there.
6. Stops if nothing changed: every package is at the commit of the last version and the working database has no declaration or description that the last version lacks.
7. Copies the working database with `VACUUM INTO` into `builds/<version>/lean_explore.db`, without embeddings, and writes `manifest.json` beside it: the commit of each package, the counts, and each file's size and SHA-256.
8. Deletes the oldest builds beyond `keep_builds`.
9. Sends the version with rsync: the data first, the manifest last. A transfer that fails is retried by the next run, even when nothing else changed.

A version is named after the UTC time of its build, such as `20260115_023000`.

The counts in the manifest compare the version with the one before it, by declaration name: `added`, `removed`, `changed` (another source text, docstring or module; a source link that only names a newer commit is no change), and `newly_described` (a description that is new or reads differently). `declarations` and `described` are totals.

### The publish run

`publish` looks at the incoming directory. The run:

1. Takes a lock on the index root and reads the incoming manifest. It stops if there is none, if that version is published already, or if its publication failed before and `--retry` is not given.
2. Copies the files the manifest lists into `staging/<version>` and checks each against its size and SHA-256. A transfer that starts during the copy makes the check fail; two versions are never mixed.
3. Copies from the live version the embedding of every description it embedded, and embeds the rest.
4. Builds the indices the extraction pipeline's index step builds: FAISS over the embeddings, BM25 over the names, the text index, and the additional embedding view when `LEAN_EXPLORE_EMBEDDING_VIEW_MODEL` is set.
5. Checks them: one vector per embedded description, one BM25 entry per declaration, the text index present, and a stored vector found by a search.
6. Moves the version into `versions/`, points `previous` at the old live version and `current` at the new one, each with an atomic rename.
7. Runs `switch_command` and waits for `health_url` to answer 200. If either fails, it puts the links back, deletes the new version, runs the switch command again and writes a marker in `failed/`, so later runs skip the version until `publish --retry`.
8. Deletes the oldest versions beyond `keep_versions`, never `current` or `previous`.

### The switch

Serve the index through the `current` link: start the backend with `LEAN_EXPLORE_DATA_DIR=<index_root>/current`. The package resolves that link once, when it is imported, so a running process stays on the version the link named when it started, and every file it opens later comes from that version. Moving the link changes nothing for a running process.

`switch_command` is therefore a command of yours that makes the backend start again on `current`: a restart, or a rolling replacement of its workers if requests must be answered throughout. Without a switch command the new version is served when the backend next restarts.

### Notifications

A run that fails or makes a new version runs `notify_command` with three variables in its environment: `LEAN_EXPLORE_INDEX_STAGE` (`build` or `publish`), `LEAN_EXPLORE_INDEX_STATUS` (`success` or `failure`) and `LEAN_EXPLORE_INDEX_SUMMARY` (the error, or the run's JSON summary). A rollback notifies too. The command gets 60 seconds, and its failure never fails the run. `notify.example.sh` writes to the journal; replace its body with a mail or chat call.

### Layout on disk

The build server's work directory:

```
<work_directory>/
  lean/<package>/source/        clone at the commit of the last run
  extraction/lean_explore.db    working database, updated in place
  builds/<version>/             lean_explore.db and manifest.json
  state.json                    last version, what it was read from, last version sent
  .run.lock
```

The serving server's index root:

```
<index_root>/
  incoming/              the version last received
  staging/<version>/     version being embedded and indexed
  versions/<version>/    published versions
  current -> versions/<version>
  previous -> versions/<version>
  failed/<version>       marker of a version whose publication failed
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
| `notify.example.sh` | A notification command. |

Hosts, users and paths in these files are placeholders.

## Registry files

`registries` lists registry files, described under "Registry files" in `docs/extraction-pipeline.md`. `registry/packages.json` in this repository is the curated list. With no registry file, the packages built into the code are extracted.

A listed file that does not exist is skipped with a warning. That is the hook for package discovery: list a second file, such as `discovered.json` in the work directory, and let a discovery step write it before the build. The build unit has a commented `ExecStartPre` line for that step. When two files name the same package or repository, the first file wins, so list the curated file first.

An entry of a registry file may come from a repository nobody has read. The build therefore only clones and reads a package: no Lake, no build script, no git hook. A package's `repo` must be an `https://` address unless `allow_file_urls` is set, which is meant for tests.

A package that is removed from the registry files is no longer fetched or read, and its declarations stay in the index until they are deleted from the working database by hand.

## Settings

Unknown keys are refused, so a misspelt setting fails the run instead of being ignored.

### Build run

| Key | Default | Meaning |
| --- | --- | --- |
| `work_directory` | required | Directory of the clones, the working database, the builds and the state. |
| `registries` | `[]` | Registry files, first wins. |
| `allow_file_urls` | `false` | Accept `file://` repositories. |
| `keep_builds` | `3` | Built versions kept. |
| `informalize.enabled` | `true` | Describe declarations. |
| `informalize.provider` | `openrouter` | `openrouter`, `codex`, `codex-server` or `claude`. |
| `informalize.model` | `null` | Model; `null` reads `LEAN_EXPLORE_INFORMALIZE_MODEL`, then the provider's default. |
| `informalize.reasoning_effort` | `null` | Reasoning effort, when the provider has one. |
| `informalize.group_size` | `8` | Declarations per request. |
| `informalize.max_concurrent` | `10` | Requests in flight. |
| `informalize.max_generated` | `100000` | Most declarations one run may send; `null` for no limit. |
| `transfer.enabled` | `false` | Send each version. |
| `transfer.destination` | `""` | rsync destination of the incoming directory. |
| `transfer.ssh_command` | `ssh -o BatchMode=yes` | The ssh command rsync uses. |
| `notify_command` | `null` | Command to run, as a list. |

Set `max_generated` a little above the largest day you expect. It is what stands between an unexpected change, such as a new prompt version or a reformatted package, and a bill for describing the whole index again.

### Publish run

| Key | Default | Meaning |
| --- | --- | --- |
| `index_root` | required | Directory of the versions and the `current` link. |
| `incoming_directory` | `<index_root>/incoming` | Where versions are received. |
| `keep_versions` | `3` | Published versions kept. |
| `embedding_model` | `null` | Model; `null` reads `LEAN_EXPLORE_EMBEDDING_MODEL`, then the search engine's default. |
| `embedding_batch_size` | `250` | Texts per batch. |
| `embedding_max_seq_length` | `512` | Longest text, in tokens. |
| `embedding_devices` | `[]` | Devices to embed on, as for `--embedding-devices`; empty picks one. |
| `reuse_embeddings` | `true` | Copy embeddings from the live version. |
| `switch_command` | `null` | Command that makes the backend load `current`, as a list. |
| `health_url` | `null` | URL that answers 200 when the backend serves. |
| `health_timeout_seconds` | `900` | How long the backend may take. |
| `notify_command` | `null` | Command to run, as a list. |

## Commands

| Command | Options | What it does |
| --- | --- | --- |
| `build SETTINGS` | `--force`, `--max-generated N` | Fetch, update, describe and send. Prints a JSON summary: `status` (`built` or `unchanged`), the version and the counts. |
| `publish SETTINGS` | `--retry` | Embed, index and switch to the received version. Prints `status` (`published` or `nothing`), the version and the counts. |
| `rollback SETTINGS` | `--to VERSION`, `--no-switch` | Make the previous version, or a named kept version, live again, and run the switch command unless `--no-switch` is given. |
| `status SETTINGS` | none | Show the live, previous and kept versions. |

`--force` makes a version even when nothing changed. `--max-generated N` replaces the limit for one run.

The exit status is 0 when the run succeeded or had nothing to do, 1 when it failed and 75 when another run holds the lock. The units treat 75 as success.

## Install on the build server

1. Create the system user `lean-index` with its home in the work directory, which it owns.
2. Clone this repository, create a virtual environment in it and run `pip install -e .`. Install the source parser as "Packages without a build" in `docs/extraction-pipeline.md` describes.
3. Copy `build.example.json` to `/etc/lean-explore/index-build.json` and set the paths, the limit and the transfer destination.
4. Copy `build-server/index-build.env.example` to `/etc/lean-explore/index-build.env`, set the key and the model, and make the file readable by root and the `lean-index` group only.
5. Create an SSH key for the transfer, readable by `lean-index` only, and record the serving server's host key in the `known_hosts` file the settings name.
6. Copy `notify.example.sh` to `/etc/lean-explore/notify.sh` and replace its body.
7. To continue an existing extraction, copy its `lean_explore.db` to `<work_directory>/extraction/lean_explore.db` before the first run. Its declarations keep their ids, and its descriptions are kept where the update finds them current. Without it the first run describes every declaration, so raise `max_generated` for that run.
8. Run it once by hand, with `"transfer": {"enabled": false}` if the serving server is not ready: `sudo -u lean-index <venv>/bin/python -m lean_explore.extract.daily build /etc/lean-explore/index-build.json`.
9. Copy the unit and timer from `build-server/` to `/etc/systemd/system`, set their paths, then run `systemctl daemon-reload` and `systemctl enable --now lean-explore-index-build.timer`.

## Install on the serving server

1. Choose the index root, owned by the user the backend runs as. The publish run runs as that user too.
2. Clone and install the package as on the build server, with the PyTorch build for the server's GPU. The parser is not needed.
3. Allow the build server to write the incoming directory only: add its public key to that user's `authorized_keys` with `command="rrsync -wo <index_root>/incoming",restrict`.
4. Copy `publish.example.json` to `/etc/lean-explore/index-publish.json` and set `switch_command` and `health_url`.
5. Copy `serving-server/index-publish.env.example` to `/etc/lean-explore/index-publish.env`.
6. Start the backend with `LEAN_EXPLORE_DATA_DIR=<index_root>/current`, after the first version is published.
7. Copy the unit and timer from `serving-server/` to `/etc/systemd/system`, set their paths and user, then run `systemctl daemon-reload` and `systemctl enable --now lean-explore-index-publish.timer`.

## Operate

- Show the live, previous and kept versions: `python -m lean_explore.extract.daily status /etc/lean-explore/index-publish.json`.
- Go back to the previous version: `python -m lean_explore.extract.daily rollback /etc/lean-explore/index-publish.json`. A second rollback undoes the first; `--to VERSION` picks any kept version.
- Publish a version again after fixing what made it fail: `publish SETTINGS --retry`.
- Allow a run that stopped at the limit: `build SETTINGS --max-generated N`.
- After changing the embedding model, set `reuse_embeddings` to `false` for one publish run, so every description is embedded again.
- Run either stage now: `systemctl start lean-explore-index-build.service` or `systemctl start lean-explore-index-publish.service`.
- Read the logs: `journalctl -u lean-explore-index-build` and `journalctl -u lean-explore-index-publish`.
- Stop the updates: `systemctl disable --now` the timer. The live version stays.

## Limits

- Declaration names are unique across packages. When two packages define the same name, the one extracted first keeps it; the update logs how many declarations of the other were skipped.
- FAISS trains at least 256 lists, so a version needs at least 256 embedded declarations.
- The build run cannot be previewed: the update changes the working database. Use a copy of the work directory to try a change.
- The serving server needs room for `keep_versions` versions, the incoming copy and the staging copy.
