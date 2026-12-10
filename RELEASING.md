# Releasing

Releases are published to PyPI by GitHub Actions ([`release.yml`](.github/workflows/release.yml))
using [trusted publishing](https://docs.pypi.org/trusted-publishers/), so no API token needs to
be stored.

## One-time setup

1. On PyPI, an owner of the `CwnSenseTagger` project opens
   <https://pypi.org/manage/project/CwnSenseTagger/settings/publishing/> and adds a GitHub
   publisher with these values:
   - Owner: `lopentu`
   - Repository: `CwnSenseTagger`
   - Workflow: `release.yml`
   - Environment: `pypi`
2. On GitHub, a repository administrator creates an environment named `pypi` under
   *Settings > Environments*. We recommend adding a maintainer under *Required reviewers*, so
   that each publication requires approval, and restricting *Deployment branches and tags* to
   tags matching `v*`.

## Each release

1. Update `version` in `pyproject.toml`, for example with `uv version --bump minor`. In
   `CHANGELOG.md`, move the `Unreleased` notes under the new version and add the date.
2. Run `uv lock` and open a pull request. Merge it after CI passes.
3. Tag the merge commit and push the tag:

   ```bash
   git switch master && git pull
   git tag -a v1.0.0 -m "CwnSenseTagger 1.0.0"
   git push origin v1.0.0
   ```

4. The release workflow checks that the tag matches the project version, builds the sdist
   and wheel, and tests the wheel on Python 3.11 and 3.14. If the `pypi` environment requires
   approval, it waits for a reviewer. It then publishes to PyPI and creates a GitHub release
   with the built files attached, a link to the PyPI release and generated notes.
5. Optionally, run the *Network tests* workflow manually to test the default model and CWN data
   end to end.

If a release is defective, publish a corrected patch release and yank the defective version on
PyPI. Do not delete it.
