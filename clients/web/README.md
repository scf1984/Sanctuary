# Sanctuary game client

The browser client for the playable slice (#292, #306). It talks to `python -m service` over HTTP
and never reads a file of the Python tree. Design decisions are in `CLAUDE.md` §3.3.

## Play

```sh
cd clients/web
npm ci
npm run build
cd ../..
python -m service --state saves/world1 --scenario first-split
```

Then open http://127.0.0.1:8765. The service serves this build at `/`.

`--scenario first-split` founds a world with the first scenario's goal, briefing and hints
(#317). Leave it out for a sandbox with no goal. The scenario is recorded when the world is
founded, so later runs on the same `--state` need only that flag. Asking an existing world for
a different scenario is refused. `python -m service --help` lists the scenarios and the other
founding flags, such as `--seed`.

## Look around

**Explore** opens the population charts, trait histograms, the species map and one animal. Click an
animal to follow it. Untick **animals** to see the ground under a crowd. **Show**, bottom left, tints the map by one of the world's fields: the ground (grass, meat, soil, height),
the climate and water, or what animals sense (scent, and the pull of grass, meat and water). A cross marks where an animal just died.

## Record a playtest

At the end of a session, with the service still running, from the repository root:

```sh
python -m clients.record http://127.0.0.1:8765 --out saves/playtest-ann
```

It writes `record-<tick>.json` and prints a summary to paste into #292.

- **With no game page open, it records the world as of its last wake,** up to an hour ago. It does
  not make the world catch up, so a returning player still sees that happen.
- **Between sessions a day apart, run it about 10 hours after the first one too.** The world keeps
  its last 40,000 ticks of metrics, about 11 hours at the live rate, and older ones are gone. The
  summary says which ticks each recording covers.

## Develop

Run the service as above, then in another terminal:

```sh
cd clients/web
npm run dev
```

Vite serves the client with hot reload and forwards API routes to the service on port 8765
(`SANCTUARY_SERVICE` overrides that).

## Checks

```sh
npm run typecheck
npm test
```

`src/api/values.ts` is generated. After changing `api/values.py`, run
`python -m api.typescript --write` from the repository root and commit the result. CI fails
while it is stale.
