CUDA_ID=${1}
if [ -z "${CUDA_ID}" ]; then
  echo "Error: must provide CUDA_ID as the first argument"
  exit 1
fi

CONFIG=${2}
if [ -z "${CONFIG}" ]; then
  echo "Error: must provide CONFIG as the second argument"
  exit 1
fi

export CUDA_VISIBLE_DEVICES=${CUDA_ID}

cd "Your Project"
echo WORK_DIR:
pwd

COMMAND="python main_hydro_context_v4.py --exp_config ${CONFIG}"
echo ${COMMAND}
eval ${COMMAND}

