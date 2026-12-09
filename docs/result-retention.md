# Generated-result retention

Normal server operation deletes each uploaded copy after processing. Original recordings outside
the job directory are never cleanup targets.

Generated output folders expire after **24 hours without use**. Cleanup runs at server startup,
before a new analysis is queued, and every ten minutes while the server is running. Closing the
server does not itself delete recent results; expired leftovers are checked on the next start.

Accessing a status, result, video or download refreshes its last-used marker. Successful completion
also refreshes it, so a long analysis does not consume its viewing period. Video/PDF responses hold
explicit protection until sending finishes or fails. Queued and running jobs cannot expire.

Cleanup examines only 12-character hexadecimal job folders immediately inside the configured
`data/jobs` work directory. A folder is removed only when all its entries are recognised generated
files: uploads, overlays, PDF reports, report temporary files and housekeeping metadata. It ignores
symlinked folders/files, nested folders, unrecognised names and folders containing user-added files.
Legacy folders without the new `.last-used` marker use their latest file/directory modification time.
Locked or inaccessible folders wait for a later pass.

Completed expired jobs are also removed from the in-memory job lookup. An expired link is no longer
available; downloading saves an independent copy on the user's device that cleanup does not touch.
The existing unknown-job response and frontend polling behaviour are unchanged.

`keep_uploads=True` is an explicit debugging mode that disables automatic result expiry as well as
retaining uploaded copies. `create_app` accepts positive `result_ttl_s` and `cleanup_interval_s` values
for controlled tests; the normal defaults are 24 hours and ten minutes.

Tests cover old/recent outputs, startup and periodic cleanup, access refresh, active/queued jobs,
downloads and failed responses, abandoned partial files, symlinks, unknown contents, originals and
saved downloads. Retention does not alter pose estimation, hit selection, scoring or advice.
