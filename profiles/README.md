# Bundled profiles

Table profiles shipped with the application. Each subdirectory is one profile:

```
<profile-id>/
  profile.json      metadata, fingerprints, resolution-independent settings
  templates/
    A/00.png  2/00.png  ...  _suit/00.png  _junk/00.png
```

These are read-only at runtime. Editing one in the app forks a copy into
`data/profiles/` so an update to the app cannot clobber a user's changes.

Build a profile with the in-app trainer, then export it from
Setup -> Table profile and drop the unzipped bundle here.
