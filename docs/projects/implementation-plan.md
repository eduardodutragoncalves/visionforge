# Projects redesign implementation plan

Use the reference for layout and visual hierarchy. The existing Engine remains the source of project data. Work is local on `feature/projects-redesign`, created from the original HEAD of `main` while preserving the dirty working tree. Do not stage unrelated files. The preceding Dashboard, dataset, validation and deployment changes are present in the same working tree. There is no publication step in this delivery.

| ID | Phase | Platform | Priority | Dependencies | State | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| PRJ-F00-COM-01 | P0 Audit, baseline and isolation | COMMON | P0 | Current checkout | DONE | Branch created, route and data audit, baseline screenshot, runnable baseline checks |
| PRJ-F01-COM-01 | P1 Shared metrics and data loading | COMMON | P0 | F00 | DONE | Five selector tests and isolated HTTP integration |
| PRJ-F02-COM-01 | P2 Workspace styling and composition | COMMON | P0 | F01 | DONE | Existing shell and shared tokens in Chromium and Electron |
| PRJ-F03-COM-01 | P3 Summary, filters and sorting | COMMON | P0 | F01–F02 | DONE | Browser tested search, filters, persisted sort and pagination |
| PRJ-F04-COM-01 | P4 Cards, coverage and table | COMMON | P0 | F01–F03 | DONE | Live covers, Unicode fixture, coverage and action routes |
| PRJ-F05-COM-01 | P5 Context menu and side panel | COMMON | P1 | F04 | DONE | Explicit project selection, keyboard menu, isolated deletion |
| PRJ-F06-COM-01 | P6 States, accessibility and large lists | COMMON | P0 | F03–F05 | DONE | Offline recovery, late response, 106 projects, six viewports and keyboard |
| PRJ-F07-LNX-01 | P7 Native Linux validation | Linux | P0 | F06 | DONE | Native package, real covers and isolated Engine workflows |
| PRJ-F07-LNX-02 | P7 Linux external deployment checks | Linux | P2 | F07-LNX-01 | BLOCKED | Remote machine and physical HiDPI configuration unavailable |
| PRJ-F07-WIN-01 | P7 Native Windows validation | Windows | P1 | F06 | BLOCKED | Native host unavailable |
| PRJ-F07-MAC-01 | P7 Native Apple Silicon and Intel validation | macOS | P1 | F06 | BLOCKED | Native host unavailable |
| PRJ-F08-CROSS-01 | P8 Regression and evidence | CROSS-PLATFORM | P0 | F06 and available F07 checks | DONE | Tests, local build, screenshots and baseline lint findings documented |
| PRJ-F09-COM-01 | P9 Local review gate | LOCAL | P0 | F08 | DONE | Local handoff ready. Owner approval remains pending. |

## P0 audit

The desktop renderer uses Electron, React, React Router, Zustand, Tailwind, Lucide and existing native IPC. The current shell already supplies the Projects nav item, compact preference, breadcrumbs and the Engine connection indicator. The application uses English labels and locale-aware date and number formatting without a separate i18n framework.

`GET /projects` returns each project's stable ID, stored name/description/analysis type and timestamps, cover ID, images/labels/classes/runs aggregates. Dataset stats are counted in SQLite. Detection counts distinct images with boxes. Classification counts distinct images with labels. Negative images without boxes do not contribute to coverage under the current API semantics. The cover is the first original image when available, via the existing cached thumbnail endpoint. The latest run timestamp is the maximum stored run creation timestamp. The training queue reports which job is active.

Existing routes are `/projects/:id/dataset`, `/projects/:id/train/setup` and `/projects/:id/models`. Dataset preferences distinguish Ingest and Labeling. The existing create POST persists project metadata. The asynchronous delete DELETE uses confirmation and WS progress plus a GET fallback. Editing, duplicating and archiving lack equivalent project operations. Object detection and classification are the types exposed by the current form. The training queue is a shared, inexpensive source of active run status. The old cards use hover-revealed content and provide a delete button when hovered.

The baseline was taken on Linux in a 1680 × 1000 Chromium viewport with existing user projects. Commands are `npm run typecheck`, desktop ESLint, `ruff check engine`, `pytest -q engine/tests -m 'not slow'`, and `vite build`. Pre-existing lint findings and test outcomes are recorded in the validation report.

## Task details and gates

- **PRJ-F00-COM-01** audits sources and captures the baseline before code changes. Acceptance is documented architecture, test baseline, local branch and preserved working state.
- **PRJ-F01-COM-01** adds `lib/projects.ts` and a page data hook. The project API and DB schema remain compatible. Both Projects and Dashboard use the same label-coverage function. The function distinguishes unknown, inconsistent and empty counts. Reuse the existing project list, training queue, thumbnail and connection events. Guard against obsolete responses and keep the last successful list on errors. Exit gate is a tested selector and network contract. Main risk is divergent completed/rounded state.
- **PRJ-F02-COM-01** makes `Projects.tsx` the workspace composition, using cohesive tokens from the existing Dashboard and existing shell routes. Page layout is grid plus contextual side content, with responsive breakdown. Gate is a working shell and no horizontal page overflow. Risk is changing shared CSS beyond the relevant tokens.
- **PRJ-F03-COM-01** adds global totals and AND-combined search/type/label-status controls. Sort is stable, locale-aware, reversible and handles unknown values. Persist only view and sort preferences. Gate is tested accent-insensitive search, combination, sort direction, shortcut and clearing filters.
- **PRJ-F04-COM-01** evolves the existing ProjectCard and adds a semantic compact table. Both share status, metrics, thumbnails and routes. Dataset/label navigation uses persisted tab selection. Native paths stay in the Engine and only local or remote HTTP thumbnail URLs reach the renderer. Gate is correct IDs and layout with real data, missing covers, near-100% progress and broken images.
- **PRJ-F05-COM-01** preserves creation/deletion adapters and adds a keyboard-operable menu. Quick actions require explicit project selection. The overview distribution is global, and recent activity derives solely from actual creation timestamps. Gate is action routing, native confirmation and harmless read-only links. The panel uses persisted creation dates and implemented routes.
- **PRJ-F06-COM-01** verifies skeletons, empty/missing states, reconnect, focus, motion and controlled table overflow. Bound mounted result pages in large datasets. Browser fixtures test scale in a disposable workspace. Gate is test coverage at the requested dimensions, with accessible labels and no duplicate aggressive polling.
- **PRJ-F07-LNX-01** uses physical Linux with build artifacts and existing repository commands. Cover Unicode and space-containing filenames and isolated real creation/labeling. State desktop package and Engine targets separately. **PRJ-F07-WIN-01** and **PRJ-F07-MAC-01** cover the same flow using native file dialogs, keyboard and DPI/Retina. Physical gates require the corresponding host.
- **PRJ-F08-CROSS-01** runs regressions, lint, build, UI fixtures, Linux and screenshots. Write UI specification, compatibility and validation reports. Mark native pending checks and pre-existing failures precisely.
- **PRJ-F09-COM-01** records local branch, commands, review checklist and rollback. Owner approval is required before any remote publication. Keep execution screenshots in a local evidence directory.

Rollback is per task file or hunk. Review `git diff` and the task-specific files before reverting. Preserve the pre-existing `Projects.tsx` query-based creation entry point and the prior Dashboard edits. No migration or data rollback is needed. Use a scratch Engine workspace for mutating tests.

The [validation report](validation.md) records the executed checks and review steps. The [platform matrix](platform-support.md) records the physical environments still needed. PRJ-F07-LNX-02 covers a second physical Engine host and native OS-level display scaling. Chromium scaling and Electron zoom were available on the local Linux host.
