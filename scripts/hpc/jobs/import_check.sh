# Sourced AFTER PYTHONPATH is exported: prove that `import geneflow` comes from this job's own tree.
#
# The venv carries an editable install pinned to the shared tree
# (venv/.../__editable__.geneflow-0.1.0.pth -> /work3/s225191/geneflow2/code/src). Exporting
# PYTHONPATH=$CODE does NOT override it, because the package sits at $CODE/src/geneflow and not
# $CODE/geneflow, so $CODE contributes nothing to the import and the .pth entry wins. A job running
# from a snapshot then isolates scripts/ ONLY, while every import geneflow.* -- loaders, effects,
# evaluation -- silently resolves to the shared tree at whatever state the last rsync left it. The
# option self-check in layer_matrix.sh passes throughout, which makes the isolation look real.
# $CODE/src must therefore come FIRST, and this checks it rather than trusting it.
GF_FILE=$("$P" -c "import geneflow; print(geneflow.__file__)" 2>/dev/null || echo "")
case "$GF_FILE" in
  "$CODE"/*)
    echo "geneflow imports from $GF_FILE" ;;
  "")
    echo "could not import geneflow at all; PYTHONPATH=$PYTHONPATH" >&2; exit 5 ;;
  *)
    echo "geneflow imports from $GF_FILE, which is NOT under $CODE." >&2
    echo "The editable install in the venv has won over PYTHONPATH, so this job would run its own" >&2
    echo "scripts against another tree's library. Put \$CODE/src first on PYTHONPATH." >&2
    exit 5 ;;
esac
