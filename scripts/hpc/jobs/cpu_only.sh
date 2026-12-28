# Sourced by every closed-form job here: refuse to run on a GPU queue.
#
# DTU HPC support opened ticket #43595 against this account because a job was sitting on a GPU node
# without touching the GPU. None of these arms can use one -- they are numpy and OpenBLAS, a ridge
# solve and a split-half correlation -- and the project's own rule is that only flow matching gets a
# GPU. A job that lands on a GPU queue by a stray --queue or an edited template would still finish,
# so nothing would ever reveal the mistake except a message from the staff. This makes it fail at
# once instead, naming the queue.
case "${LSB_QUEUE:-}" in
  *gpu*|*a100*|*v100*)
    echo "refusing to run on queue '$LSB_QUEUE': this job is CPU-only (numpy and OpenBLAS, no" >&2
    echo "GPU code at all), and holding a GPU idle is what DTU support raised ticket #43595" >&2
    echo "about. Resubmit it to a CPU queue such as milan." >&2
    exit 4
    ;;
esac
