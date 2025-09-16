// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import "../interfaces/IAuth.sol";
import "@openzeppelin/contracts/access/Ownable.sol";

contract PrescriptionSC is Ownable {
    IAuth public authContract;

    enum PrescriptionStatus { ISSUED, FULFILLED, CANCELLED }

    struct Prescription {
        address patient;
        address doctor;
        string medication; // Hashed or encrypted in a real system
        uint256 issueDate;
        PrescriptionStatus status;
    }

    Prescription[] public prescriptions;
    mapping(address => uint256[]) public patientPrescriptions;
    
    event PrescriptionIssued(uint256 indexed prescriptionId, address indexed patient, address indexed doctor);
    event PrescriptionFulfilled(uint256 indexed prescriptionId);

    constructor(address initialOwner, address _authContractAddress) Ownable(initialOwner) {
        authContract = IAuth(_authContractAddress);
    }

    function issuePrescription(address _patient, string memory _medication) external returns (uint256) {
        require(authContract.getRole(msg.sender) == IAuth.Role.DOCTOR, "Rx: Caller not a doctor");
        require(authContract.getRole(_patient) == IAuth.Role.PATIENT, "Rx: Target not a patient");

        uint256 prescriptionId = prescriptions.length;
        prescriptions.push(Prescription({
            patient: _patient,
            doctor: msg.sender,
            medication: _medication,
            issueDate: block.timestamp,
            status: PrescriptionStatus.ISSUED
        }));
        patientPrescriptions[_patient].push(prescriptionId);

        emit PrescriptionIssued(prescriptionId, _patient, msg.sender);
        return prescriptionId;
    }

    function fulfillPrescription(uint256 _prescriptionId) external {
        // In a real system, this would be restricted to a "Pharmacist" role
        Prescription storage rx = prescriptions[_prescriptionId];
        require(rx.status == PrescriptionStatus.ISSUED, "Rx: Not an active prescription");
        
        rx.status = PrescriptionStatus.FULFILLED;
        emit PrescriptionFulfilled(_prescriptionId);
    }
}