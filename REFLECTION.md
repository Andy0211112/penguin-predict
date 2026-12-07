# Reflection — Yuan-Hong Lin (Andy0211112)

## What I learned

### A tool or practice that was new to me

The biggest new things for me were GitHub Actions and Docker Compose. Before this
course, I ran my experiments as scripts on my own laptop, and I never checked if
another person could run them. Now every push runs isort, black, flake8, pylint and
pytest on GitHub, so I see problems before I merge. When I push a tag such as
`v0.1.0`, CI builds the Docker image and pushes it to Docker Hub. I also learned to
work through branches and pull requests, even on a solo project. Writing a short
review for each PR made me check what I really changed.

### One problem and how I solved it

My `.venv` folder was committed to Git. One command added `.env` to the end of
`.gitignore`, but the file did not end with a new line. The two lines became one
line, `.venv/.env`, so Git stopped ignoring `.venv`. Then 1872 files from the
virtual environment went into a commit, and a push got stuck because PyTorch files
are very large. I fixed `.gitignore`, removed `.venv` from the index with
`git rm --cached`, removed it from the whole history with `git filter-repo`, and
created the GitHub repo again with clean history. I learned to run `git status`
and `git show --stat` before I push, and that history matters, not only the
current files.

### What the three Rs mean to me now

- Repeatability: I run the command-line tool twice on the same CSV, and `diff`
  shows the two JSON outputs are identical.
- Replicability: the Release image on Docker Hub, used as a CLI and as an API,
  gives exactly the same JSON as my local run. To get this, I had to fix the
  TabICL checkpoint, the random seed and the device (CPU), and pin package versions.
- Reproducibility: this needs very different conditions, for example another team
  collecting new penguin data and getting a similar accuracy. My tests check that
  the code does what I declared. They do not prove that the model is scientifically
  right.

## My plan for applying it

### Where I will use this

My research is about applications of tabular foundation models such as TabPFN and
TabICL. My experiments now are scripts and notebooks, and it is hard to rerun an
old result exactly.

### First three steps

1. Put my experiment code into a Python package with a `venv` and pinned
   requirements, including the PyTorch build, with the checkpoint and seeds fixed
   in code.
2. Add pytest tests for the data cleaning and train/test split, plus one
   repeatability test for a small model run, and run them in GitHub Actions on
   every push.
3. Build a Docker image for one benchmark experiment and share it with my advisor,
   so the result table can be rerun with one `docker run` command.

### When, and how I will know it worked

- Step 1 by the end of December 2026, step 2 by mid-January 2027, step 3 by the
  end of February 2027.
- It worked if CI is green on every merge, if running the same experiment twice
  gives identical results, and if my advisor can run the Docker image and get the
  same table as I do.
