import logging
import time

from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)


class APIError(Exception):
    def __init__(self, status_code):
        self.status_code = status_code
        super().__init__(f"API Error: {status_code}")


def should_retry(exception):
    return isinstance(exception, APIError) and (
        exception.status_code == 429 or 500 <= exception.status_code < 600
    )


def log_retry(retry_state: RetryCallState):
    attempt = retry_state.attempt_number
    wait_time = retry_state.next_action.sleep

    error = retry_state.outcome.exception()

    logger.warning(
        f"Attempt {attempt} failed ({error.status_code}) -> wait {wait_time:g} s"
    )


attempts = 0


@retry(
    wait=wait_exponential(min=1, max=20),
    stop=stop_after_attempt(5),
    retry=retry_if_exception(should_retry),
    before_sleep=log_retry,
    reraise=True,
)
def mock_api_call():
    global attempts
    attempts += 1

    if attempts <= 2:
        raise APIError(429)

    return "API call succeeded!"


if __name__ == "__main__":
    start = time.time()

    try:
        result = mock_api_call()
        print(result)
    except APIError as error:
        print(f"Request failed: {error}")

    print(f"Total attempts: {attempts}")
    print(f"Total time: {time.time() - start:.2f} seconds")
