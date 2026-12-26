import io
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from app.core.config import settings
from app.core.exceptions import StorageError
from app.services.storage import StorageAdapter


def test_storage_adapter_creates_path_style_s3_client(monkeypatch):
    """Kiểm tra StorageAdapter khởi tạo boto3 client với addressing_style='path' cho RustFS."""
    monkeypatch.setattr(settings, "STORAGE_ACCESS_KEY", "test-access")
    monkeypatch.setattr(settings, "STORAGE_SECRET_KEY", "test-secret")
    mock_client = MagicMock()
    with patch("app.services.storage.boto3.client", return_value=mock_client) as mock_boto:
        adapter = StorageAdapter(bucket_name="sia-documents")
        client = adapter.client

    assert client is mock_client
    call_kwargs = mock_boto.call_args.kwargs
    assert call_kwargs["config"].s3 == {"addressing_style": "path"}
    assert call_kwargs["config"].connect_timeout == 5
    assert call_kwargs["config"].read_timeout == 15
    assert call_kwargs["config"].retries == {"max_attempts": 2, "mode": "standard"}


def test_storage_adapter_raises_when_credentials_missing(monkeypatch):
    """Kiểm tra StorageAdapter báo lỗi sớm khi thiếu STORAGE_ACCESS_KEY hoặc STORAGE_SECRET_KEY."""
    monkeypatch.setattr(settings, "STORAGE_ACCESS_KEY", "")
    monkeypatch.setattr(settings, "STORAGE_SECRET_KEY", "   ")
    adapter = StorageAdapter(bucket_name="sia-documents")

    with pytest.raises(StorageError, match="STORAGE_ACCESS_KEY"):
        _ = adapter.client


def test_storage_adapter_download_file_success_and_empty_key():
    """Kiểm tra download_file đọc đúng bytes và từ chối key rỗng."""
    body_stream = io.BytesIO(b"hello rustfs")
    mock_client = MagicMock()
    mock_client.get_object.return_value = {"Body": body_stream}

    adapter = StorageAdapter(s3_client=mock_client, bucket_name="sia-documents")
    data = adapter.download_file("documents/sample.pdf")

    assert data == b"hello rustfs"
    mock_client.get_object.assert_called_once_with(
        Bucket="sia-documents",
        Key="documents/sample.pdf",
    )

    with pytest.raises(StorageError):
        adapter.download_file("   ")


def test_download_rejects_large_object_before_reading():
    client = MagicMock()
    body = MagicMock()
    client.get_object.return_value = {"Body": body, "ContentLength": 50_000_001}

    with pytest.raises(StorageError, match="50 MB"):
        StorageAdapter(s3_client=client).download_file("large.pdf")

    body.read.assert_not_called()
    body.close.assert_called_once()


@pytest.mark.parametrize("metadata", [{}, {"ContentLength": 16}])
def test_download_checks_stream_size_at_boundary(monkeypatch, metadata):
    monkeypatch.setattr("app.services.storage.MAX_UPLOAD_FILE_SIZE_BYTES", 16)
    monkeypatch.setattr("app.services.storage.UPLOAD_READ_CHUNK_SIZE_BYTES", 8)
    client = MagicMock()
    adapter = StorageAdapter(s3_client=client)
    exact = io.BytesIO(b"x" * 16)
    client.get_object.return_value = {"Body": exact, **metadata}
    assert adapter.download_file("exact.pdf") == b"x" * 16
    assert exact.closed

    oversized = MagicMock(wraps=io.BytesIO(b"x" * 17))
    client.get_object.return_value = {"Body": oversized, **metadata}
    with pytest.raises(StorageError, match="50 MB"):
        adapter.download_file("oversized.pdf")
    oversized.read.assert_called_with(1)
    oversized.close.assert_called_once()


def test_storage_adapter_upload_text_and_error_handling():
    """Kiểm tra upload_text ghi UTF-8 markdown và map ClientError sang StorageError."""
    mock_client = MagicMock()
    adapter = StorageAdapter(s3_client=mock_client, bucket_name="sia-documents")

    adapter.upload_text("extracted/doc-1.md", "# Quy chế đào tạo")
    mock_client.put_object.assert_called_once_with(
        Bucket="sia-documents",
        Key="extracted/doc-1.md",
        Body="# Quy chế đào tạo".encode(),
        ContentType="text/markdown; charset=utf-8",
    )

    mock_client.put_object.side_effect = ClientError(
        {"Error": {"Code": "InternalError", "Message": "S3 failed"}},
        "PutObject",
    )
    with pytest.raises(StorageError):
        adapter.upload_text("extracted/doc-1.md", "content")


def test_storage_adapter_delete_file_success_idempotent_and_errors():
    """Kiểm tra delete_file xóa object, bỏ qua NoSuchKey/404 và map lỗi khác sang StorageError."""
    mock_client = MagicMock()
    adapter = StorageAdapter(s3_client=mock_client, bucket_name="sia-documents")

    adapter.delete_file("  extracted/doc-1.md  ")
    mock_client.delete_object.assert_called_once_with(
        Bucket="sia-documents",
        Key="extracted/doc-1.md",
    )

    with pytest.raises(StorageError):
        adapter.delete_file("   ")

    for missing_code in ("NoSuchKey", "404", "NotFound"):
        mock_client.delete_object.side_effect = ClientError(
            {"Error": {"Code": missing_code, "Message": "Not found"}},
            "DeleteObject",
        )
        adapter.delete_file("extracted/missing.md")

    mock_client.delete_object.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "Forbidden"}},
        "DeleteObject",
    )
    with pytest.raises(StorageError):
        adapter.delete_file("extracted/forbidden.md")
