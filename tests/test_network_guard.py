"""pytest is configured to refuse connections that leave this machine."""

import socket
from urllib.parse import urlsplit

import pytest
from pytest_socket import SocketConnectBlockedError

from hermes_kemory.config import DEFAULT_BASE_URL


# pytest-socket also warns when it blocks; here the block is the point.
@pytest.mark.filterwarnings("ignore:A test tried to use socket:UserWarning")
def test_connecting_to_the_default_kemory_url_is_blocked() -> None:
    host = urlsplit(DEFAULT_BASE_URL).hostname

    with socket.socket() as sock:
        sock.settimeout(1.0)  # bounds the attempt if the guard is ever missing
        with pytest.raises(SocketConnectBlockedError, match=f'with host "{host}"'):
            sock.connect((host, 443))
