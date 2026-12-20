# G1 source provenance

Pinned URLs and full SHA-256 are in sources.json. Use python -m tools.prepare_assets --verify to fetch into the ignored artifacts/g1/assets directory. Existing mismatches fail. Original license files are retained.

Doosan Robotics doosan-robot2 (humble, arm/dsr_description2) supplies the A0912 URDF, 14 visual and 14 collision COLLADA meshes. Copyright 2024 Doosan Robotics Inc. The repository LICENSE is BSD-3-Clause, package.xml declares Apache License 2.0. Both allow local use and modification. The upstream tree at this revision has no separate A0912 license/NOTICE and no mesh XML copyright element was found. For local simulation preserve both notices, mark modifications, no endorsement. Do not publish the converted files or originals before confirming applicable redistribution requirements. Consult original LICENSE and https://www.apache.org/licenses/LICENSE-2.0.

Menagerie robotiq_2f85 (ROS-Industrial, Copyright 2013) supplies 2f85.xml and eight STL meshes. Preserve hand/LICENSE (BSD-2-Clause) including copyright, conditions and disclaimer in any redistribution.

Local changes: COLLADA scene transforms to STL, scale from URDF, then MuJoCo compilation. Gripper base_mount is fixed on link_6. Reference https://assets.robotiq.com/website-assets/support_documents/document/2F-85_2F-140_UR_PDF_20210623.pdf section 5.1.2. Mount face alignment is a simulation assumption from mesh geometry, not hardware bolt pattern certification. No real robot calibration is implied.
