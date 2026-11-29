"""JSON API untuk website admin (login Firebase, akses dibatasi ADMIN_EMAILS)."""

import logging
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import AdminIdentity, require_admin_user
from app.core.uploads import save_pdf_upload
from app.database.models import AcademicEvent, Dokumen
from app.database.session import get_db
from app.ingestion.pipeline import ingestion_pipeline
from app.rag.vector_store import vector_store

logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/admin", tags=["Admin API"], dependencies=[Depends(require_admin_user)]
)
Kategori = Literal["akademik", "kemahasiswaan", "etika", "sop", "umum"]


def _doc_json(d: Dokumen) -> dict:
    return {
        "id": d.id,
        "nama": d.nama,
        "filename": d.filename,
        "kategori": d.kategori,
        "tahun": d.tahun,
        "jumlah_halaman": d.jumlah_halaman,
        "jumlah_chunk": d.jumlah_chunk,
        "tipe_pdf": d.tipe_pdf,
        "status_ingest": d.status_ingest,
        "created_at": d.created_at.isoformat() if d.created_at else None,
    }


@router.get("/me")
def me(admin: AdminIdentity = Depends(require_admin_user)):
    return {"email": admin.email, "name": admin.name}


@router.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(Dokumen).order_by(Dokumen.created_at.desc()).all()
    return {
        "total": len(docs),
        "total_chunks": vector_store.count_chunks(),
        "documents": [_doc_json(d) for d in docs],
    }


@router.post("/documents")
def upload_document(
    file: UploadFile = File(...),
    nama: str = Form(""),
    kategori: Kategori = Form("akademik"),
    tahun: int = Form(2026, ge=1900, le=2100),
    db: Session = Depends(get_db),
):
    """Upload PDF -> OCR bila scan -> chunk -> embedding -> siap dipakai chatbot."""
    path = save_pdf_upload(file)
    clean_name = (
        nama.strip() or Path((file.filename or "dokumen").replace("\\", "/")).stem
    )[:255]
    try:
        result = ingestion_pipeline.ingest_pdf(
            pdf_path=str(path), db=db, nama=clean_name, kategori=kategori, tahun=tahun
        )
    except Exception:
        logger.error("Admin upload ingestion failed")
        raise HTTPException(
            503, "Ingestion gagal. Periksa konfigurasi embedding (GEMINI_API_KEY)."
        ) from None
    if result.get("status") != "success":
        raise HTTPException(422, "PDF tidak menghasilkan teks yang dapat diindeks.")
    doc = db.query(Dokumen).filter(Dokumen.id == result["document_id"]).first()
    return {"status": "success", "document": _doc_json(doc)}


@router.delete("/documents/{document_id}")
def delete_document(document_id: int, db: Session = Depends(get_db)):
    doc = db.query(Dokumen).filter(Dokumen.id == document_id).first()
    if not doc:
        raise HTTPException(404, "Dokumen tidak ditemukan.")
    filename = doc.filename
    vector_store.delete_by_document_id(doc.id)
    db.query(AcademicEvent).filter_by(source_document_id=doc.id).update(
        {"source_document_id": None}
    )
    db.delete(doc)
    db.commit()
    # Hapus file fisik hanya jika berada di folder upload dan tidak dipakai dokumen lain.
    root = Path(settings.UPLOAD_DIR).resolve()
    target = (root / filename).resolve()
    if (
        target.is_relative_to(root)
        and target.is_file()
        and not db.query(Dokumen).filter(Dokumen.filename == filename).first()
    ):
        target.unlink(missing_ok=True)
    return {"status": "success"}


# ---------------------------------------------------------------- Mahasiswa
from datetime import datetime, timezone  # noqa: E402
from typing import Annotated, Optional  # noqa: E402

from pydantic import BaseModel, ConfigDict, Field, StringConstraints  # noqa: E402
from sqlalchemy import or_  # noqa: E402

from app.core.security import _clean_student_name, firebase_verifier  # noqa: E402
from app.database.models import Mahasiswa  # noqa: E402

STUDENT_DOMAIN = "@student.umrah.ac.id"
Short = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class StudentIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    nim: Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^\d{6,20}$")]
    nama: Short
    fakultas: Optional[Short] = None
    prodi: Optional[Short] = None
    semester: int = Field(1, ge=1, le=30)
    total_sks: int = Field(0, ge=0, le=300)
    ipk: float = Field(0, ge=0, le=4)
    mk_lulus: list[Short] = Field(default_factory=list, max_length=150)
    status: Literal["aktif", "cuti", "lulus", "nonaktif"] = "aktif"


def _student_json(s: Mahasiswa) -> dict:
    return {
        "nim": s.nim, "nama": s.nama, "email": s.email, "fakultas": s.fakultas,
        "prodi": s.prodi, "semester": s.semester, "total_sks": s.total_sks,
        "ipk": s.ipk, "mk_lulus": s.mk_lulus or [], "status": s.status,
    }


@router.get("/students")
def list_students(q: str = "", db: Session = Depends(get_db)):
    query = db.query(Mahasiswa)
    if q.strip():
        like = f"%{q.strip()}%"
        query = query.filter(or_(Mahasiswa.nim.like(like), Mahasiswa.nama.ilike(like)))
    rows = query.order_by(Mahasiswa.nim).limit(500).all()
    return {"total": len(rows), "students": [_student_json(s) for s in rows]}


@router.post("/students", status_code=201)
def create_student(body: StudentIn, db: Session = Depends(get_db)):
    email = f"{body.nim}{STUDENT_DOMAIN}"
    if db.query(Mahasiswa).filter(
        or_(Mahasiswa.nim == body.nim, Mahasiswa.email == email)
    ).first():
        raise HTTPException(409, "NIM ini sudah terdaftar.")
    student = Mahasiswa(email=email, **body.model_dump())
    db.add(student)
    db.commit()
    return {"status": "success", "student": _student_json(student)}


@router.put("/students/{nim}")
def update_student(nim: str, body: StudentIn, db: Session = Depends(get_db)):
    if body.nim != nim:
        raise HTTPException(400, "NIM tidak boleh diubah.")
    student = db.query(Mahasiswa).filter(Mahasiswa.nim == nim).first()
    if not student:
        raise HTTPException(404, "Mahasiswa tidak ditemukan.")
    for key, value in body.model_dump(exclude={"nim"}).items():
        setattr(student, key, value)
    db.commit()
    return {"status": "success", "student": _student_json(student)}


@router.delete("/students/{nim}")
def delete_student(nim: str, db: Session = Depends(get_db)):
    student = db.query(Mahasiswa).filter(Mahasiswa.nim == nim).first()
    if not student:
        raise HTTPException(404, "Mahasiswa tidak ditemukan.")
    db.delete(student)
    db.commit()
    return {"status": "success"}


# --------------------------------------------------------------------- Akun
def _iso(ms) -> Optional[str]:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat() if ms else None


@router.get("/accounts")
def list_accounts(db: Session = Depends(get_db)):
    """Akun Firebase yang pernah login ke aplikasi (butuh service account asli)."""
    try:
        from firebase_admin import auth

        app = firebase_verifier._get_app()
        users = []
        for user in auth.list_users(app=app).iterate_all():
            users.append(user)
            if len(users) >= 1000:
                break
    except HTTPException:
        raise
    except Exception:
        logger.error("Gagal mengambil daftar akun Firebase")
        raise HTTPException(
            503, "Daftar akun butuh file service account Firebase yang valid."
        ) from None
    have = {e.lower() for (e,) in db.query(Mahasiswa.email).all()}
    accounts = []
    for u in users:
        email = (u.email or "").lower()
        meta = u.user_metadata
        nim = email.split("@")[0] if email.endswith(STUDENT_DOMAIN) else None
        accounts.append({
            "email": email,
            "name": _clean_student_name(u.display_name, nim) if nim else (u.display_name or ""),
            "nim": nim,
            "created": _iso(meta.creation_timestamp),
            "last_sign_in": _iso(meta.last_sign_in_timestamp),
            "has_master": email in have,
        })
    accounts.sort(key=lambda a: a["last_sign_in"] or "", reverse=True)
    return {"total": len(accounts), "accounts": accounts}