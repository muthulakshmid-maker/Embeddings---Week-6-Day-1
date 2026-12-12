import unittest

from retry_handler import APIError, should_retry
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)


class TestRetryRules(unittest.TestCase):
    def test_400_not_retried(self):
        attempts = 0

        @retry(
            wait=wait_exponential(min=1, max=20),
            stop=stop_after_attempt(5),
            retry=retry_if_exception(should_retry),
            reraise=True,
        )
        def api_call():
            nonlocal attempts
            attempts += 1
            raise APIError(400)

        with self.assertRaises(APIError):
            api_call()

        self.assertEqual(attempts, 1)

    def test_401_not_retried(self):
        attempts = 0

        @retry(
            wait=wait_exponential(min=1, max=20),
            stop=stop_after_attempt(5),
            retry=retry_if_exception(should_retry),
            reraise=True,
        )
        def api_call():
            nonlocal attempts
            attempts += 1
            raise APIError(401)

        with self.assertRaises(APIError):
            api_call()

        self.assertEqual(attempts, 1)


if __name__ == "__main__":
    unittest.main()


# Exponential Backoff and Jitter:
# Exponential backoff increases the waiting time after each failed request.
# For example, the wait time can increase from 1 to 2 to 4 seconds.
# Jitter adds a random delay to prevent many clients retrying simultaneously.
