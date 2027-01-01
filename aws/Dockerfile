FROM public.ecr.aws/lambda/python:3.14

ENV PIP_NO_CACHE_DIR=1

# XGBoost requires the OpenMP runtime on Linux.
RUN dnf install -y libgomp && dnf clean all

COPY Pipfile Pipfile.lock ./
RUN pip install pipenv \
    && pipenv install --system --deploy --ignore-pipfile

COPY lambda_function.py predict.py train.py model.bin ${LAMBDA_TASK_ROOT}/

CMD ["lambda_function.lambda_handler"]
