"""Docscan package."""

from .pipeline import DocumentDetectionError, ProcessResult, process_document, process_document_image

__all__ = ["DocumentDetectionError", "ProcessResult", "process_document", "process_document_image"]
