// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import "../interfaces/IAuth.sol";
import "@openzeppelin/contracts/access/Ownable.sol";

contract AppointmentSC is Ownable {
    IAuth public authContract;

    struct Appointment {
        address patient;
        address doctor;
        uint256 startTime;
        uint256 endTime;
        bool cancelled;
    }

    Appointment[] public appointments;
    mapping(address => uint256[]) public doctorAppointments;
    mapping(address => uint256[]) public patientAppointments;

    event AppointmentBooked(uint256 indexed appointmentId, address indexed patient, address indexed doctor, uint256 startTime);
    event AppointmentCancelled(uint256 indexed appointmentId);

    constructor(address initialOwner, address _authContractAddress) Ownable(initialOwner) {
        authContract = IAuth(_authContractAddress);
    }

    function bookAppointment(address _doctor, uint256 _startTime, uint256 _duration) external returns (uint256) {
        require(authContract.getRole(msg.sender) == IAuth.Role.PATIENT, "Appt: Caller not a patient");
        require(authContract.getRole(_doctor) == IAuth.Role.DOCTOR, "Appt: Target not a doctor");
        require(_startTime > block.timestamp, "Appt: Start time must be in the future");
        require(_duration > 0 && _duration <= 3 hours, "Appt: Invalid duration");

        uint256 endTime = _startTime + _duration;
        // Basic check for overlapping appointments for the doctor
        for(uint i = 0; i < doctorAppointments[_doctor].length; i++) {
            Appointment storage appt = appointments[doctorAppointments[_doctor][i]];
            if (!appt.cancelled) {
                require(_startTime >= appt.endTime || endTime <= appt.startTime, "Appt: Doctor is unavailable");
            }
        }

        uint256 appointmentId = appointments.length;
        appointments.push(Appointment({
            patient: msg.sender,
            doctor: _doctor,
            startTime: _startTime,
            endTime: endTime,
            cancelled: false
        }));

        doctorAppointments[_doctor].push(appointmentId);
        patientAppointments[msg.sender].push(appointmentId);

        emit AppointmentBooked(appointmentId, msg.sender, _doctor, _startTime);
        return appointmentId;
    }

    function cancelAppointment(uint256 _appointmentId) external {
        Appointment storage appt = appointments[_appointmentId];
        require(msg.sender == appt.patient || msg.sender == appt.doctor, "Appt: Not authorized");
        require(!appt.cancelled, "Appt: Already cancelled");

        appt.cancelled = true;
        emit AppointmentCancelled(_appointmentId);
    }
}