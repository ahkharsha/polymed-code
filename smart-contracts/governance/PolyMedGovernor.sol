// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import "@openzeppelin/contracts/governance/Governor.sol";
import "@openzeppelin/contracts/governance/extensions/GovernorSettings.sol";
import "@openzeppelin/contracts/governance/extensions/GovernorTimelockControl.sol";
import "@openzeppelin/contracts/governance/extensions/GovernorVotes.sol";
import "@openzeppelin/contracts/governance/extensions/GovernorCountingSimple.sol";

/**
 * @title PolyMedGovernor
 * @notice The core DAO contract for governing the PolyMed ecosystem.
 * It uses a governance token for voting and a Timelock for executing proposals.
 */
contract PolyMedGovernor is Governor, GovernorSettings, GovernorTimelockControl, GovernorVotes, GovernorCountingSimple {
    constructor(
        IVotes _token,
        TimelockController _timelock
    )
        Governor("PolyMedGovernor")
        // These settings are examples. For Polygon, a block is ~2.2s.
        // Voting delay of 1 block is ~2 seconds.
        // Voting period of 45818 blocks is ~1.15 days, not 1 week. A week is ~274909 blocks.
        GovernorSettings(
            1, /* votingDelay: 1 block */
            274909, /* votingPeriod: ~1 week in blocks */
            0 /* proposalThreshold: 0 tokens needed to propose */
        )
        GovernorTimelockControl(_timelock)
        GovernorVotes(_token)
    {}

    // --- The following functions are overrides required by Solidity ---
    // These resolve the conflicts between the parent Governor contracts.

    function votingDelay() public view override(IGovernor, GovernorSettings) returns (uint256) {
        return super.votingDelay();
    }

    function votingPeriod() public view override(IGovernor, GovernorSettings) returns (uint256) {
        return super.votingPeriod();
    }

    function proposalThreshold() public view override(Governor, GovernorSettings) returns (uint256) {
        return super.proposalThreshold();
    }

    function state(uint256 proposalId) public view override(Governor, GovernorTimelockControl) returns (ProposalState) {
        return super.state(proposalId);
    }

    function propose(address[] memory targets, uint256[] memory values, bytes[] memory calldatas, string memory description)
        public override(Governor, IGovernor) returns (uint256)
    {
        return super.propose(targets, values, calldatas, description);
    }
    
    function _queueOperations(uint256 proposalId, address[] memory targets, uint256[] memory values, bytes[] memory calldatas, bytes32 descriptionHash)
        internal
        override(Governor, GovernorTimelockControl)
        returns (uint48)
    {
        return super._queueOperations(proposalId, targets, values, calldatas, descriptionHash);
    }

    function _executeOperations(uint256 proposalId, address[] memory targets, uint256[] memory values, bytes[] memory calldatas, bytes32 descriptionHash)
        internal
        override(Governor, GovernorTimelockControl)
    {
        super._executeOperations(proposalId, targets, values, calldatas, descriptionHash);
    }

    function _cancel(address[] memory targets, uint256[] memory values, bytes[] memory calldatas, bytes32 descriptionHash)
        internal
        override(Governor, GovernorTimelockControl)
        returns (uint256)
    {
        return super._cancel(targets, values, calldatas, descriptionHash);
    }

    function _executor()
        internal
        view
        override(Governor, GovernorTimelockControl)
        returns (address)
    {
        return super._executor();
    }

    function supportsInterface(bytes4 interfaceId)
        public
        view
        override(Governor, GovernorTimelockControl)
        returns (bool)
    {
        return super.supportsInterface(interfaceId);
    }
}