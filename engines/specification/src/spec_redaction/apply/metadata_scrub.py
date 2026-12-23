"""
PDF metadata scrubbing functionality.
"""
import fitz  # PyMuPDF
from typing import List, Dict, Any
import logging
import os
import tempfile
import shutil

logger = logging.getLogger(__name__)


class MetadataScrubber:
    """Scrubs metadata and hidden data from PDF documents."""

    def __init__(self):
        """Initialize the metadata scrubber."""
        logger.info("MetadataScrubber initialized")

    def scrub_all_metadata(self, input_pdf: str, output_pdf: str = None,
                           preserve_graphics: bool = False) -> str:
        """
        Scrub all metadata and hidden data from a PDF.

        Args:
            input_pdf: Path to input PDF
            output_pdf: Path to output PDF (if None, overwrites input)

        Returns:
            Path to the scrubbed PDF
        """
        if output_pdf is None:
            output_pdf = input_pdf

        doc = fitz.open(input_pdf)

        if preserve_graphics:
            for page in doc:
                for annotation in list(page.annots() or []):
                    if annotation.type[0] not in {fitz.PDF_ANNOT_STAMP, fitz.PDF_ANNOT_INK}:
                        page.delete_annot(annotation)
            doc.bake(annots=True, widgets=True)

        # Remove document-management metadata and other hidden PDF payloads
        # before setting the standard Info dictionary to empty values.
        if hasattr(doc, "scrub"):
            doc.scrub(
                attached_files=True,
                clean_pages=False,
                embedded_files=True,
                javascript=True,
                metadata=True,
                remove_links=True,
                reset_fields=True,
                reset_responses=True,
                thumbnails=True,
                xml_metadata=True,
            )

        # Clear standard metadata
        doc.set_metadata({
            "author": "",
            "creator": "",
            "producer": "",
            "title": "",
            "subject": "",
            "keywords": "",
            "creationDate": "",
            "modDate": "",
            "trapped": ""
        })

        # Remove XMP metadata
        try:
            if hasattr(doc, "del_xml_metadata"):
                doc.del_xml_metadata()
            else:
                doc.set_xmp_metadata("")
            logger.debug("Removed XMP metadata")
        except Exception as e:
            logger.warning(f"Could not remove XMP metadata: {e}")

        # Remove annotations and form widgets
        annotation_count = 0
        for page_num in range(len(doc)):
            page = doc[page_num]
            for link in page.get_links():
                page.delete_link(link)
            annots = list(page.annots() or [])
            if annots:
                for annot in annots:
                    page.delete_annot(annot)
                    annotation_count += 1
            widgets = list(page.widgets() or [])
            if widgets:
                for widget in widgets:
                    page.delete_widget(widget)
                    annotation_count += 1
        if annotation_count > 0:
            logger.debug(f"Removed {annotation_count} annotations")

        # Remove bookmarks/outline
        try:
            doc.set_toc([])
            logger.debug("Removed bookmarks/outline")
        except Exception as e:
            logger.warning(f"Could not remove bookmarks: {e}")

        # Remove embedded files
        try:
            ef_list = doc.embfile_names()
            for ef_name in ef_list:
                doc.embfile_del(ef_name)
            if ef_list:
                logger.debug(f"Removed {len(ef_list)} embedded files")
        except Exception as e:
            logger.warning(f"Could not remove embedded files: {e}")

        # Save the scrubbed document
        # When overwriting, we need to save to temp first, then replace
        if output_pdf == input_pdf:
            import tempfile
            import shutil
            temp_fd, temp_path = tempfile.mkstemp(suffix='.pdf')
            os.close(temp_fd)
            doc.save(temp_path, garbage=4, deflate=True, clean=False)
            doc.close()
            shutil.move(temp_path, output_pdf)
        else:
            doc.save(output_pdf, garbage=4, deflate=True, clean=False)
            doc.close()

        logger.info(f"Metadata scrubbed: {input_pdf} -> {output_pdf}")
        return output_pdf

    def scrub_specific_metadata(self, input_pdf: str, fields_to_scrub: List[str],
                               output_pdf: str = None) -> str:
        """
        Scrub specific metadata fields from a PDF.

        Args:
            input_pdf: Path to input PDF
            fields_to_scrub: List of metadata fields to scrub
            output_pdf: Path to output PDF (if None, overwrites input)

        Returns:
            Path to the scrubbed PDF
        """
        if output_pdf is None:
            output_pdf = input_pdf

        doc = fitz.open(input_pdf)

        # Get current metadata
        metadata = doc.metadata

        # Scrub specified fields
        for field in fields_to_scrub:
            if field in metadata:
                metadata[field] = ""

        # Set the modified metadata
        doc.set_metadata(metadata)
        doc.save(output_pdf, garbage=4, deflate=True, clean=False)
        doc.close()

        logger.info(f"Specific metadata scrubbed: {input_pdf} -> {output_pdf}")
        return output_pdf

    def get_metadata_report(self, pdf_path: str) -> Dict[str, Any]:
        """
        Get a report of metadata in a PDF.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Dictionary containing metadata information
        """
        doc = fitz.open(pdf_path)

        report = {
            "info_dict": doc.metadata,
            "has_xmp": False,
            "xmp_length": 0,
            "annotation_count": 0,
            "bookmark_count": 0,
            "embedded_file_count": 0,
            "page_label_count": 0
        }

        # Check XMP
        try:
            xmp = doc.xmp_metadata()
            if xmp:
                report["has_xmp"] = True
                report["xmp_length"] = len(xmp)
        except:
            pass

        # Count annotations
        for page_num in range(len(doc)):
            page = doc[page_num]
            annots = list(page.annots() or [])
            if annots:
                report["annotation_count"] += len(annots)

        # Count bookmarks
        try:
            outline = doc.get_toc()
            report["bookmark_count"] = len(outline) if outline else 0
        except:
            pass

        # Count embedded files
        try:
            ef_list = doc.embfile_names()
            report["embedded_file_count"] = len(ef_list) if ef_list else 0
        except:
            pass

        # Count page labels with values
        try:
            for page_num in range(len(doc)):
                label = doc.page_label(page_num)
                if label is not None and label != "":
                    report["page_label_count"] += 1
        except:
            pass

        doc.close()
        return report