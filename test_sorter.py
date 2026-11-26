from app import (
    MoveRequest,
    _process_and_store,
    download_zip,
    load_samples,
    move_document,
    reset_all,
    sorter,
)


def test_ml_sorting_and_pipeline() -> None:
    reset_all()
    sorter.reset_learned()

    # 1. Test 10 sample documents in Smart Auto-Sort mode
    data = load_samples(mode="smart")
    assert data["total_documents"] == 10
    assert data["total_folders"] >= 5

    folder_map = {
        doc["filename"]: folder["name"]
        for folder in data["folders"]
        for doc in folder["documents"]
    }
    assert folder_map["biology_lecture_notes.txt"] == "School Documents"
    assert folder_map["calculus_homework_set3.txt"] == "School Documents"
    assert folder_map["history_essay_syllabus.txt"] == "School Documents"
    assert folder_map["electric_utility_bill_oct.txt"] == "Finance & Bills"
    assert folder_map["bank_statement_checking.txt"] == "Finance & Bills"
    assert folder_map["medical_prescription_clinic.txt"] == "Medical & Health"
    assert folder_map["apartment_lease_agreement.txt"] == "Legal & Contracts"
    assert folder_map["flight_itinerary_tokyo.txt"] == "Personal & Travel"

    # 2. Test moving a document & teaching the ML model
    first_doc = data["folders"][0]["documents"][0]
    moved_state = move_document(
        MoveRequest(doc_id=first_doc["id"], target_folder="Custom Archive")
    )
    assert any(f["name"] == "Custom Archive" for f in moved_state["folders"])

    # 3. Test ZIP download
    zip_resp = download_zip()
    assert zip_resp.media_type == "application/zip"

    # 4. Test Pure Auto-Discover clustering mode on custom unknown docs
    reset_all()
    raw_items = [
        ("pasta_recipe.txt", b"Boil spaghetti pasta in salted water with garlic olive oil and basil."),
        ("cake_baking.txt", b"Bake chocolate cake with flour sugar butter and vanilla extract in oven."),
        ("soccer_match.txt", b"World cup soccer match goalkeeper penalty kick stadium referee."),
        ("tennis_open.txt", b"Tennis tournament grand slam racket serve match set tiebreak."),
    ]
    cdata = _process_and_store(raw_items, mode="cluster")
    assert cdata["total_documents"] == 4
    assert cdata["total_folders"] >= 2

    # Clean up after test
    reset_all()
    sorter.reset_learned()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    test_ml_sorting_and_pipeline()
