import zipfile
import pandas as pd
from dal_turing.audit import audit_archive, classify_role


def test_classify_role_uses_path_components():
    assert classify_role("train/T01.csv") == "train"
    assert classify_role("contestant/test_data.csv") == "other"


def test_audit_archive_reports_full_hash_and_schema(tmp_path):
    archive = tmp_path / "tiny.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("train/T01.csv", "id,x,G1\n1,2.0,1\n2,3.0,0\n")
        zf.writestr("test/T01.csv", "id,x\n3,4.0\n")
    result = audit_archive(archive)
    assert result["member_count"] == 2
    assert result["csv_count"] == 2
    assert len(result["archive_sha256"]) == 64
    assert result["csv_files"][0]["rows"] == 2
