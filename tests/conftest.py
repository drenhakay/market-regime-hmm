import pytest
from threadpoolctl import threadpool_limits


@pytest.fixture(autouse=True, scope='session')
def one_thread():
    # several BLAS threads can sum in a different order on each run, which changes the last
    # decimals; the results were produced on one thread, and the reproducibility tests need it
    with threadpool_limits(limits=1):
        yield
