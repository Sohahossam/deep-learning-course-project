# Publish the revised submission

Use a clean, up-to-date clone of the team repository. Keep its existing history. Place the extracted Maritime_Guardian directory under the clone as submission/ and place the final PDF and PowerPoint beside this file inside submission/. Link to submission/README.md from the top of the repository README and identify older paper and presentation folders as historical drafts.

From the clone root, review the files before publishing. Use an unused tag if maritime-course-v2 already exists.

    git status --short
    git add README.md submission
    git diff --cached --stat
    git commit -m "Release verified coastal forecasting study and tanker sensitivity analysis"
    git tag -a maritime-course-v2 -m "Course submission with paper, slides and replication code"
    git push origin HEAD
    git push origin maritime-course-v2

Verify the tag on GitHub and submit its link. The experiment commit in the manuscript records provenance. The submission tag identifies the revised files. Each member must submit their own confidential course evaluation separately.
